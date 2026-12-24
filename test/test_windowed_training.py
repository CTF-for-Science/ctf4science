"""Tests of the training procedure shared by the generalized LSTM, Transformer and TiDE, on synthetic buildings."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

MODELS = Path(__file__).resolve().parents[1] / "models"
for name in ("generalized_lstm", "generalized_transformer", "tide"):
    sys.path.insert(0, str(MODELS / name))

from generalized_lstm import GeneralizedLSTM
from generalized_transformer import GeneralizedTransformer
from tide import TiDE

from ctf4science import trial_control
from ctf4science import windowed_training as wt

# On a CPU, vmap has no fast rule for attention and warns about it.
pytestmark = pytest.mark.filterwarnings("ignore:There is a performance drop")

CASES = {
    "lstm": (GeneralizedLSTM, {"hidden_size": 16, "num_layers": 2}),
    "transformer": (GeneralizedTransformer, {"d_model": 16, "num_layers": 1, "n_heads": 4}),
    "tide": (
        TiDE,
        {"hidden_size": 32, "num_layers": 2, "temporal_width": 4, "decoder_output_dim": 4, "temporal_hidden": 16},
    ),
}
TRAINING = {
    "learning_rate": 3e-3,
    "batch_size": 32,
    "max_steps": 60,
    "warmup_steps": 5,
    "eval_every": 20,
    "holdout_windows": 256,
    "seed": 1,
    "checkpoint_seconds": 0,
}


def synthetic(rows, buildings, excitations, seed=0):
    """Simulate single-capacity buildings under shared weather: (rows, buildings * excitations, 5), float32."""
    rng = np.random.default_rng(seed)
    t = np.arange(rows)
    sun = np.maximum(0, np.sin(2 * np.pi * (t / 96 - 0.25)))
    outdoor = 278 + 6 * np.sin(2 * np.pi * (t / 96 - 0.35)) + np.cumsum(rng.normal(0, 0.05, rows))
    loss, gain = rng.uniform(0.005, 0.02, buildings), rng.uniform(0.2, 0.5, buildings)
    blocks = []
    for _ in range(excitations):
        u = np.repeat(rng.uniform(0, 1, (rows // 16 + 1, buildings)), 16, axis=0)[:rows]
        x = np.zeros((rows, buildings, 5))
        x[:, :, 0], x[:, :, 1], x[:, :, 2] = 100 * sun[:, None], 400 * sun[:, None], outdoor[:, None]
        x[:, :, 4] = u
        temperature = np.full(buildings, 294.0)
        for i in range(rows):
            temperature = temperature + loss * (outdoor[i] - temperature) + gain * u[i] + 0.05 * sun[i]
            x[i, :, 3] = temperature
        blocks.append(x)
    return np.concatenate(blocks, axis=1).astype(np.float32)


SOURCES = synthetic(1500, 6, 3)
TARGETS = synthetic(2200, 4, 1, seed=5)


def windows(series, horizon, n=5):
    starts = np.linspace(0, len(series) - 96 - horizon, n).astype(int)
    lookback = np.stack([series[s : s + 96] for s in starts])
    future = np.stack([series[s + 96 : s + 96 + horizon] for s in starts])
    return lookback, (future[..., [0, 1, 2, 4]] if horizon > 1 else None), future[..., 3]


def make(case, horizon, folder, zero_shot=None, **overrides):
    """Return a model that checkpoints in `folder`; with a `zero_shot` folder, a few-shot one."""
    cls, architecture = CASES[case]
    group = SimpleNamespace(
        name="test", horizon=horizon, few_shot=zero_shot is not None, checkpoint_dir=folder, zero_shot_dir=zero_shot
    )
    return cls({"model": {**architecture, **TRAINING, **overrides}}, group)


def make_zero_shot_network(case, folder):
    """Return the finished zero-shot network in `folder`."""
    model = make(case, 96, folder)
    model.fit([SOURCES])
    return model.network


@pytest.fixture(params=CASES)
def case(request):
    return request.param


@pytest.fixture(params=[1, 96])
def horizon(request):
    return request.param


def test_untrained_network_is_persistence(case, horizon):
    cls, architecture = CASES[case]
    network = cls.build_network(cls.__new__(cls), architecture, horizon)
    past, future = torch.randn(3, 96, 6), torch.randn(3, horizon, 4) if horizon > 1 else None
    assert torch.equal(network(past, future), torch.zeros(3, horizon))


def test_stacked_copies_match_single_networks(case, horizon):
    cls, architecture = CASES[case]
    device = wt.get_device()
    networks = [cls.build_network(cls.__new__(cls), architecture, horizon).to(device) for _ in range(3)]
    for network in networks:
        for p in network.parameters():
            torch.nn.init.normal_(p, std=0.2)
    params = {
        k: torch.stack([dict(n.named_parameters())[k].detach() for n in networks]).requires_grad_()
        for k, _ in networks[0].named_parameters()
    }
    past = torch.randn(3, 4, 96, 6, device=device)
    future = torch.randn(3, 4, horizon, 4, device=device) if horizon > 1 else None
    out = wt.stacked_forward(networks[0], params, past, future)
    singles = [n(past[i], None if future is None else future[i]) for i, n in enumerate(networks)]
    torch.testing.assert_close(out, torch.stack(singles), atol=1e-4, rtol=1e-4)
    out.square().sum().backward()
    for i, (n, single) in enumerate(zip(networks, singles)):
        single.square().sum().backward()
        for k, p in n.named_parameters():
            torch.testing.assert_close(params[k].grad[i], p.grad, atol=1e-3, rtol=1e-3)


def test_zero_shot_beats_persistence_and_ignores_batching(case, horizon, tmp_path):
    model = make(case, horizon, tmp_path, max_steps=300)
    model.fit([SOURCES])
    assert model.log["pretrain"]["best_heldout_mae"] < 0.9 * model.log["pretrain"]["persistence_heldout_mae"]
    lookback, covariates, _ = windows(TARGETS, horizon)
    ids = np.arange(4)
    full = model.predict(lookback, covariates, ids)
    assert full.shape == (5, horizon, 4)
    part = model.predict(lookback[1:2, :, 2:3], None if covariates is None else covariates[1:2, :, 2:3], ids[2:3])
    np.testing.assert_allclose(part, full[1:2, :, 2:3], atol=1e-3)


def test_resume_equals_uninterrupted(case, tmp_path, monkeypatch):
    whole = make(case, 96, tmp_path / "zs")
    whole.fit([SOURCES])
    tuned = make(case, 96, tmp_path / "fs", tmp_path / "zs")
    tuned.fit([SOURCES, TARGETS])

    save, calls = wt.save_atomic, []

    def killed_at_second_checkpoint(obj, path):
        save(obj, path)
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt

    def run(*args, data):
        calls.clear()
        monkeypatch.setattr(wt, "save_atomic", killed_at_second_checkpoint)
        with pytest.raises(KeyboardInterrupt):
            make(*args).fit(data)
        monkeypatch.setattr(wt, "save_atomic", save)
        model = make(*args)
        model.fit(data)
        return model

    again = run(case, 96, tmp_path / "zs2", data=[SOURCES])
    for k, v in whole.network.state_dict().items():
        torch.testing.assert_close(again.network.state_dict()[k], v, atol=1e-5, rtol=1e-4)
    again = run(case, 96, tmp_path / "fs2", tmp_path / "zs", data=[SOURCES, TARGETS])
    for k, v in tuned.stacked.items():
        torch.testing.assert_close(again.stacked[k], v, atol=1e-5, rtol=1e-4)


def test_fine_tuning_adapts_each_copy_to_its_building(case, horizon, tmp_path):
    make(case, horizon, tmp_path / "zs").fit([SOURCES])
    model = make(case, horizon, tmp_path / "fs", tmp_path / "zs", max_steps=100, learning_rate=1e-3)
    model.fit([SOURCES, TARGETS])
    log = model.log["finetune"]
    assert log["heldout_mae_after"] < log["heldout_mae_before"]
    lookback, covariates, _ = windows(TARGETS, horizon)
    same = np.repeat(lookback[:, :, :1], 2, axis=2)
    z = None if covariates is None else np.repeat(covariates[:, :, :1], 2, axis=2)
    out = model.predict(same, z, np.array([3, 1]))
    assert not np.allclose(out[..., 0], out[..., 1])
    np.testing.assert_allclose(model.predict(same, z, np.array([1, 3]))[..., ::-1], out, atol=1e-3)


def test_fine_tuning_does_not_depend_on_sharding(case, tmp_path):
    make(case, 96, tmp_path / "zs").fit([SOURCES])
    lookback, covariates, _ = windows(TARGETS, 96)
    settings = {"eval_every": 5, "patience": 1}  # copies stop at different steps
    whole = make(case, 96, tmp_path / "all", tmp_path / "zs", **settings)
    whole.fit([SOURCES, TARGETS])
    expected = whole.predict(lookback, covariates, np.arange(4))
    for i, columns in enumerate(([0], [1, 2, 3])):
        part = make(case, 96, tmp_path / f"shard{i}", tmp_path / "zs", **settings)
        part.fit([SOURCES, TARGETS[:, columns]])
        out = part.predict(lookback[:, :, columns], covariates[:, :, columns], np.arange(len(columns)))
        np.testing.assert_allclose(out, expected[..., columns], atol=2e-3)


def test_windows_per_pass_changes_only_rounding(case, tmp_path):
    make(case, 96, tmp_path / "zs").fit([SOURCES])
    batch = np.stack([TARGETS[start : start + 192] for start in range(0, 800, 50)])  # (window, time, building, channel)
    batch = torch.tensor(batch.transpose(2, 0, 1, 3), device=wt.get_device())
    signatures, losses, gradients = {}, {}, {}
    for size in (None, 4096, 32):  # the setting left out, its default, and one copy per pass
        settings = {} if size is None else {"windows_per_pass": size}
        folder = tmp_path / f"fs{size}"
        model = make(case, 96, folder, tmp_path / "zs", max_steps=10, eval_every=5, **settings)
        model.fit([SOURCES, TARGETS])
        signatures[size] = torch.load(folder / "finetuned.pt", weights_only=True)["signature"]
        losses[size] = np.array(model.log["finetune"]["history"])

        # Compare gradients at the same parameters: over many steps, Adam amplifies rounding in tiny ones
        params = {
            name: value.detach().expand(4, *value.shape).clone().requires_grad_()
            for name, value in make_zero_shot_network(case, tmp_path / "zs").named_parameters()
        }
        model._finetune_step(params, batch, torch.optim.SGD(params.values(), lr=0.0), grad_clip=1.0)
        gradients[size] = {name: value.grad for name, value in params.items()}

    assert signatures[None] == signatures[4096] != signatures[32]
    np.testing.assert_array_equal(losses[4096], losses[None])
    np.testing.assert_allclose(losses[32], losses[None], rtol=1e-4)
    for name, gradient in gradients[None].items():
        torch.testing.assert_close(gradients[32][name], gradient, atol=1e-6, rtol=1e-4)


# Networks at the ends of the search spaces: settings, copies, and the plan that they need
LARGE = {
    "lstm": {"hidden_size": 512, "num_layers": 4},
    "transformer": {"d_model": 384, "num_layers": 4, "n_heads": 4},
    "tide": {
        "hidden_size": 1024,
        "num_layers": 4,
        "temporal_width": 4,
        "decoder_output_dim": 8,
        "temporal_hidden": 128,
    },
}
FIRST_ROUND = {
    "lstm": {"hidden_size": 256, "num_layers": 3},
    "transformer": {"d_model": 256, "num_layers": 3, "n_heads": 4},
    "tide": {"hidden_size": 512, "num_layers": 2, "temporal_width": 4, "decoder_output_dim": 8, "temporal_hidden": 128},
}


def plan_of(case, architecture, horizon, copies, windows_per_pass):
    cls = CASES[case][0]
    with torch.device("meta"):
        network = cls.build_network(cls.__new__(cls), architecture, horizon)
    n_parameters = sum(p.numel() for p in network.parameters())
    return wt.finetuning_plan(n_parameters, cls.bytes_per_window(architecture, horizon), copies, windows_per_pass)


@pytest.mark.parametrize("copies", [64, 144])
def test_networks_of_the_first_round_are_fine_tuned_as_before(case, horizon, copies):
    windows_per_pass = 1024 if case == "transformer" else 4096  # as in the configs of that round
    parts, planned = plan_of(case, FIRST_ROUND[case], horizon, copies, windows_per_pass)
    assert (parts, planned) == ([slice(0, copies)], windows_per_pass)


@pytest.mark.parametrize(
    ("case", "copies", "sizes", "windows_per_pass"),
    [
        ("lstm", 64, {64}, 512),
        ("lstm", 144, {72}, 512),
        ("transformer", 64, {64}, 256),
        ("transformer", 144, {72}, 256),
        ("tide", 64, {21, 22}, 2048),
        ("tide", 144, {20, 21}, 4096),
    ],
)
def test_large_networks_are_fine_tuned_in_parts(case, copies, sizes, windows_per_pass):
    parts, planned = plan_of(case, LARGE[case], 96, copies, 4096)
    assert planned == windows_per_pass
    assert {part.stop - part.start for part in parts} == sizes
    assert [i for part in parts for i in range(copies)[part]] == list(range(copies))


def in_parts(monkeypatch, case):
    """Leave room for the parameters of 2 copies only, so that the 4 targets are fine-tuned in 2 parts."""
    cls, architecture = CASES[case]
    n_parameters = sum(p.numel() for p in cls.build_network(cls.__new__(cls), architecture, 96).parameters())
    monkeypatch.setattr(wt, "FINETUNE_PARAMETER_MEMORY", 2.5 * n_parameters * wt.BYTES_PER_PARAMETER)


def test_fine_tuning_in_parts_is_like_separate_fits(case, tmp_path, monkeypatch):
    make(case, 96, tmp_path / "zs").fit([SOURCES])
    halves = []
    for i, columns in enumerate(([0, 1], [2, 3])):
        halves.append(make(case, 96, tmp_path / f"half{i}", tmp_path / "zs"))
        halves[i].fit([SOURCES, TARGETS[:, columns]])
    in_parts(monkeypatch, case)
    parted = make(case, 96, tmp_path / "parted", tmp_path / "zs")
    parted.fit([SOURCES, TARGETS])
    for name, value in parted.stacked.items():
        assert torch.equal(value, torch.cat([half.stacked[name] for half in halves]))
    log = parted.log["finetune"]
    assert [part["copies"] for part in log["parts"]] == [2, 2] and log["copies"] == 4
    for key in ("heldout_mae_before", "heldout_mae_after"):
        assert log[key] == pytest.approx(np.mean([half.log["finetune"][key] for half in halves]))
    assert sorted(p.name for p in (tmp_path / "parted").iterdir()) == ["finetuned.pt", "fit_log.json"]
    again = make(case, 96, tmp_path / "parted", tmp_path / "zs")
    again._train_on_targets = None  # training would call it
    again.fit([SOURCES, TARGETS])
    for name, value in parted.stacked.items():
        assert torch.equal(again.stacked[name], value)


@pytest.mark.parametrize("n_saves", [2, 3, 4, 6, 8, 9])
def test_fine_tuning_in_parts_resumes(n_saves, tmp_path, monkeypatch):
    make("tide", 96, tmp_path / "zs").fit([SOURCES])
    in_parts(monkeypatch, "tide")
    whole = make("tide", 96, tmp_path / "whole", tmp_path / "zs")
    whole.fit([SOURCES, TARGETS])
    save, paths = wt.save_atomic, []

    def killed(obj, path):
        save(obj, path)
        paths.append(path.name)
        # Each part saves 3 states and its result; the last file holds all parts
        if len(paths) == n_saves:
            raise KeyboardInterrupt

    monkeypatch.setattr(wt, "save_atomic", killed)
    with pytest.raises(KeyboardInterrupt):
        make("tide", 96, tmp_path / "resumed", tmp_path / "zs").fit([SOURCES, TARGETS])
    monkeypatch.setattr(wt, "save_atomic", save)
    resumed = make("tide", 96, tmp_path / "resumed", tmp_path / "zs")
    resumed.fit([SOURCES, TARGETS])
    for name, value in whole.stacked.items():
        torch.testing.assert_close(resumed.stacked[name], value, atol=1e-5, rtol=1e-4)
    assert sorted(p.name for p in (tmp_path / "resumed").iterdir()) == ["finetuned.pt", "fit_log.json"]


class RecordingControl(trial_control.TrialControl):
    """Records what training reports; stops at a given step."""

    def __init__(self, stop_at=None):
        super().__init__()
        self.stop_at, self.reports, self.final, self.checks = stop_at, [], None, 0

    def check_time(self):
        self.checks += 1

    def report(self, step, error, seconds_per_forecast):
        assert seconds_per_forecast > 0
        self.reports.append((step, error))
        if step == self.stop_at:
            raise trial_control.TrialStopped(trial_control.STOPPED_EARLY, "test")

    def finish(self, error):
        self.final = error


def test_training_reports_its_held_out_error(case, tmp_path, monkeypatch):
    """Reports hold the best held-out MAE so far, and do not change the training."""
    silent = make(case, 96, tmp_path / "silent")
    silent.fit([SOURCES])
    control = RecordingControl()
    with trial_control.activate(control):
        model = make(case, 96, tmp_path / "zs")
        model.fit([SOURCES])
    log = model.log["pretrain"]
    assert log["history"] == silent.log["pretrain"]["history"]
    maes = [mae for _, _, mae in log["history"]]
    assert control.reports == [(20, min(maes[:1])), (40, min(maes[:2]))]
    assert (control.final, control.checks, control.max_steps) == (min(maes), 60, 60)

    in_parts(monkeypatch, case)
    control = RecordingControl()
    with trial_control.activate(control):
        model = make(case, 96, tmp_path / "fs", tmp_path / "zs")
        model.fit([SOURCES, TARGETS])
    assert [step for step, _ in control.reports] == [20, 40, 60, 80, 100]  # 2 parts of 60 steps
    log = model.log["finetune"]
    assert control.reports[2][1] == pytest.approx(log["parts"][0]["heldout_mae_after"])
    assert control.final == pytest.approx(log["heldout_mae_after"])


@pytest.mark.parametrize("few_shot", [False, True])
def test_a_stopped_trial_keeps_its_log(few_shot, tmp_path):
    folder, data, zero_shot = tmp_path / "fit", [SOURCES], None
    if few_shot:
        zero_shot, data = tmp_path / "zs", [SOURCES, TARGETS]
        make("tide", 96, zero_shot).fit([SOURCES])
    model = make("tide", 96, folder, zero_shot)
    with trial_control.activate(RecordingControl(stop_at=40)), pytest.raises(trial_control.TrialStopped):
        model.fit(data)
    log = json.loads((folder / "fit_log.json").read_text())
    assert log["stopped"] == {"outcome": "stopped_early", "reason": "test"}
    assert log["finetune" if few_shot else "pretrain"]["steps"] == 40
    assert not (folder / "pretrained.pt").exists() and not (folder / "finetuned.pt").exists()


def test_weight_decay_is_a_setting(tmp_path, monkeypatch):
    used, original = [], torch.optim.AdamW

    def recording_adamw(params, lr, weight_decay):
        used.append(weight_decay)
        return original(params, lr=lr, weight_decay=weight_decay)

    monkeypatch.setattr(torch.optim, "AdamW", recording_adamw)
    make("tide", 96, tmp_path / "default", max_steps=2).fit([SOURCES])
    make("tide", 96, tmp_path / "zs", max_steps=2, weight_decay=0.1).fit([SOURCES])
    make("tide", 96, tmp_path / "fs", tmp_path / "zs", max_steps=2, weight_decay=0.001).fit([SOURCES, TARGETS])
    assert used == [0.01, 0.1, 0.001]


@pytest.mark.parametrize("num_layers", [1, 2, 3, 4])
def test_number_of_layers(case, num_layers, tmp_path):
    make(case, 96, tmp_path / "zs", max_steps=2, num_layers=num_layers).fit([SOURCES])
    model = make(case, 96, tmp_path / "fs", tmp_path / "zs", max_steps=2)  # takes the layers from the network
    model.fit([SOURCES, TARGETS])
    lookback, covariates, _ = windows(TARGETS, 96)
    assert model.predict(lookback, covariates, np.arange(4)).shape == (5, 96, 4)


def test_future_u_can_be_hidden(case, tmp_path):
    make(case, 96, tmp_path / "zs", future_u=False).fit([SOURCES])
    model = make(case, 96, tmp_path / "fs", tmp_path / "zs")  # inherits the setting
    model.fit([SOURCES, TARGETS])
    lookback, covariates, _ = windows(TARGETS, 96)
    other_u, other_weather = covariates.copy(), covariates.copy()
    other_u[..., 3] = 1 - other_u[..., 3]
    other_weather[..., 2] += 5
    expected = model.predict(lookback, covariates, np.arange(4))
    np.testing.assert_array_equal(model.predict(lookback, other_u, np.arange(4)), expected)
    assert not np.allclose(model.predict(lookback, other_weather, np.arange(4)), expected)


def test_finished_fits_are_loaded(tmp_path):
    first = make("tide", 96, tmp_path / "zs")
    first.fit([SOURCES])
    again = make("tide", 96, tmp_path / "zs")
    again._eval_network = None  # training would call it
    again.fit([SOURCES])
    assert again.log["pretrain"] == first.log["pretrain"]


def test_few_shot_needs_a_matching_zero_shot_network(tmp_path):
    model = make("tide", 96, tmp_path / "fs", tmp_path / "zs")
    with pytest.raises(FileNotFoundError, match="has not finished"):
        model.fit([SOURCES, TARGETS])
    model.group.zero_shot_dir = None
    with pytest.raises(FileNotFoundError, match="zero_shot_checkpoint_dir"):
        model.fit([SOURCES, TARGETS])
    make("tide", 96, tmp_path / "zs").fit([SOURCES])
    model.group.zero_shot_dir = tmp_path / "zs"
    with pytest.raises(ValueError, match="other source data"):
        model.fit([synthetic(1500, 6, 3, seed=9), TARGETS])


@pytest.mark.parametrize("n_columns", [144, 1350])
def test_no_held_out_building_is_trained_on_in_any_excitation(n_columns, tmp_path, monkeypatch):
    # Record the columns that pretraining draws windows from: for training and scaling, and for early stopping
    draws, original = [], wt.draw_windows

    def recording_draw_windows(series, columns, *args, **kwargs):
        draws.append(columns)
        return original(series, columns, *args, **kwargs)

    monkeypatch.setattr(wt, "draw_windows", recording_draw_windows)
    sources = np.random.default_rng(0).normal(size=(300, n_columns, 5)).astype(np.float32)
    make("tide", 96, tmp_path / "zs", max_steps=2).fit([sources])

    scaling, held, *training = [set((c % (n_columns // 3)).tolist()) for c in draws]
    assert len(training) == 2 and len(held) == round(0.1 * n_columns / 3)
    assert not held & (scaling | set().union(*training))
    assert len(draws[1]) == 3 * len(held)  # all excitations of the held-out buildings


def test_source_columns_are_blocks_of_the_same_buildings():
    """The assumption behind the holdout, checked on the real building list where it exists."""
    from ctf4science import data_module

    try:
        ids = data_module.load_building_ids("buildings")["sources"]
        subset = data_module.load_tuning_subset("buildings")["source_train_ids"]
    except FileNotFoundError:
        pytest.skip("the buildings dataset is not here")
    for columns in (ids, [i for i in ids if i in set(subset)]):
        n = len(columns) // 3
        assert len(columns) in (144, 1350) and len(set(columns)) == n
        assert columns[:n] == columns[n : 2 * n] == columns[2 * n :]


@pytest.mark.parametrize("n_columns", [100, 3])
def test_columns_that_are_not_blocks_stop_the_fit(n_columns, tmp_path):
    with pytest.raises(ValueError, match="blocks"):
        make("tide", 96, tmp_path / "zs").fit([np.zeros((300, n_columns, 5), dtype=np.float32)])


def test_a_checkpoint_of_other_settings_stops_the_fit(tmp_path):
    make("tide", 96, tmp_path / "zs", max_steps=2).fit([SOURCES])
    with pytest.raises(ValueError, match="other settings"):
        make("tide", 96, tmp_path / "zs", max_steps=3).fit([SOURCES])


def test_no_leak_of_the_forecast_period(horizon):
    window = torch.from_numpy(SOURCES[None, : 96 + horizon, 0].copy())
    lookback, covariates, change = wt.split_window(window, horizon)
    assert lookback.shape == (1, 96, 5) and change.shape == (1, horizon)
    assert covariates is None if horizon == 1 else torch.equal(covariates, window[:, 96:, [0, 1, 2, 4]])
