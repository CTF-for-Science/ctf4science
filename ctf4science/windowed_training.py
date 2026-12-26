r"""Shared training procedure for neural networks that forecast windows of the buildings dataset.

`WindowedNeuralModel` implements the model interface of the windowed runner (``fit`` and
``predict``) for any network that maps a lookback window and, optionally, known future
covariates to the change of the indoor temperature. A model folder subclasses it and only
defines the network (see `models/generalized_lstm`, `models/generalized_transformer` and
`models/tide`).

Zero-shot groups pretrain one network on windows drawn from all source buildings. Few-shot
groups load that network and fine-tune one copy per target building, all copies in the same
optimizer step (their parameters are stacked along a leading axis). If the copies of a large network
do not fit into the GPU memory together, fixed parts of the buildings are fine-tuned one after another
(see `finetuning_plan`).

Within a tuning run, training reports its held-out MAE to `ctf4science.trial_control`, which may stop
a weak or too slow trial.

PyTorch is not a dependency of ``ctf4science``, so it is imported inside the functions.
"""

import hashlib
import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ctf4science import trial_control

LOOKBACK = 96
TARGET_CHANNEL = 3
COVARIATE_CHANNELS = [0, 1, 2, 4]  # diffuse solar, direct solar, outdoor temperature, u
N_PAST_FEATURES = 6  # the 4 covariates, the indoor temperature, its difference from the last seen value
LEVEL_FEATURE = 4  # index of the indoor temperature among the past features
N_FUTURE_FEATURES = 4
SOURCE_EXCITATIONS = 3  # source columns are 3 blocks (PI, PRBS, ramp) of the same buildings

# Training step s draws its batch with random stream s. These two streams are far beyond any step.
SCALING_DRAW = 2**31 - 1
HOLDOUT_DRAW = 2**31 - 2

# Fixed training parameters. A config may override any of them under ``model:``.
TRAINING_DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "predict_batch": 4096,
    "checkpoint_seconds": 300,  # time between saved states; 144 fine-tuned copies take a few GB
}
PRETRAIN_DEFAULTS: dict[str, Any] = {
    "max_steps": 40000,
    "warmup_steps": 500,
    "eval_every": 1000,
    "patience": 10,  # evaluations without improvement
    "future_u": True,  # False hides the control signal of the forecast period from the network
    "holdout_fraction": 0.1,  # share of the training buildings kept for early stopping
    "holdout_windows": 8192,
}
FINETUNE_DEFAULTS: dict[str, Any] = {
    "max_steps": 500,
    "warmup_steps": 20,
    "eval_every": 25,
    "patience": 6,
    "holdout_rows": 1344,  # the last 2 weeks of the target data, kept for early stopping
    "holdout_windows": 128,  # per building, evenly spaced
}
# Copies x batch size in one pass of fine-tuning (model setting ``windows_per_pass``). Large networks use less
# (see `finetuning_plan`). Other values change results by rounding only, but training amplifies that.
DEFAULT_WINDOWS_PER_PASS = 4096

# GPU memory planned for fine-tuning, for a GPU with 24 GB. The rest is for the data and for fragmentation.
GIB = 1024**3
FINETUNE_MEMORY = 20.5 * GIB
# Part of it that the copies' parameters may take. Every parameter is held 6 times, as float32: its value, gradient,
# best value, two averages of AdamW, and a copy while a checkpoint is saved.
FINETUNE_PARAMETER_MEMORY = 12.5 * GIB
BYTES_PER_PARAMETER = 6 * 4


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def get_device():
    """Return the CUDA device, or the CPU where no GPU was requested (tests)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("SLURM_GPUS_ON_NODE", "0") not in ("", "0"):
        raise RuntimeError("This job has a GPU, but PyTorch cannot use it")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed NumPy and PyTorch and ask cuDNN for deterministic kernels."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic cuDNN LSTMs
    np.random.seed(seed)  # noqa: NPY002 -- seeds the global generator on purpose
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def step_generator(seed: int, step: int, device):
    """Return a generator that depends only on `seed` and `step`, so a resumed run draws the same batches."""
    import torch

    return torch.Generator(device=device).manual_seed(seed * 1_000_003 + step)


def save_atomic(obj: Any, path: Path) -> None:
    """``torch.save`` to a temporary file, then rename, so a killed job never leaves half a checkpoint."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fingerprint(array: np.ndarray) -> str:
    """Return a short hash of an array's shape and of every 997th row."""
    digest = hashlib.sha1(str(array.shape).encode())
    digest.update(np.ascontiguousarray(array[::997]).tobytes())
    return digest.hexdigest()[:12]


def signature(parts: dict[str, Any]) -> str:
    """Return a short hash of a JSON-serialisable dictionary."""
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def load_state(path: Path, sig: str, device) -> dict[str, Any] | None:
    """Load a checkpoint if it exists; one written with other settings or data is an error."""
    import torch

    if not path.exists():
        return None
    state = torch.load(path, map_location=device, weights_only=True)
    if state["signature"] != sig:
        raise ValueError(
            f"{path} belongs to other settings or data. Nothing was deleted; use a new --run-id (full run) or "
            "model.batch_id (tuning trial)."
        )
    return state


def copy_tensors(tensors: dict[str, Any]) -> dict[str, Any]:
    """Return detached copies of the tensors in a dictionary."""
    return {name: value.detach().clone() for name, value in tensors.items()}


def series_on_device(array: np.ndarray, device):
    """Copy a (time, building, channel) array to the device as a (building, time, channel) tensor."""
    import torch

    return torch.tensor(array).to(device).transpose(0, 1).contiguous()


def learning_rate_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up followed by cosine decay to 1% of the peak."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.01 + 0.99 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))


def set_learning_rate(optimizer, step: int, hp: dict[str, Any]) -> None:
    """Set the learning rate of training step `step`."""
    factor = learning_rate_factor(step, hp["warmup_steps"], hp["max_steps"])
    for group in optimizer.param_groups:
        group["lr"] = hp["learning_rate"] * factor


def holdout_columns(n_columns: int, fraction: float, seed: int) -> np.ndarray:
    r"""Choose the source columns kept for early stopping, whole buildings at a time.

    The source columns are 3 blocks (PI, PRBS, ramp) of the same buildings in the same order
    in the tuning subset: with n columns, i, i + n/3 and i + 2n/3 are one building.

    Returns
    -------
    ndarray of bool, shape (n_columns,)
        True for held-out columns. A building is held out in all its excitations or in none.

    Raises
    ------
    ValueError
        If the columns do not divide into blocks of at least 2 buildings.
    """
    if n_columns % SOURCE_EXCITATIONS != 0 or n_columns < 2 * SOURCE_EXCITATIONS:
        raise ValueError(
            f"{n_columns} source columns are not {SOURCE_EXCITATIONS} blocks of the same (at least 2) buildings, "
            "so no whole building can be held out for early stopping"
        )
    n_buildings = n_columns // SOURCE_EXCITATIONS
    n_hold = min(n_buildings - 1, max(1, round(fraction * n_buildings)))
    shuffled = np.random.default_rng(seed).permutation(n_buildings)
    is_held_out = np.zeros(n_buildings, dtype=bool)
    is_held_out[shuffled[:n_hold]] = True
    return np.tile(is_held_out, SOURCE_EXCITATIONS)


class Scaler:
    r"""Input and output scaling, from training data only.

    Inputs are z-scored per channel over all training columns. The network's output, the change
    from the last seen indoor temperature, is divided by the root mean square of that change. With
    ``future_u=False``, the control signal of the forecast period is replaced by 0. The setting is
    saved with the network, so fine-tuning and prediction follow it.
    """

    def __init__(self, mean, std, delta, future_u: bool = True):
        self.mean = mean
        self.std = std
        self.delta = delta
        self.future_u = future_u

    @classmethod
    def from_windows(cls, series, columns, horizon: int, seed: int, future_u: bool = True) -> "Scaler":
        """Compute the scaling from `series` (building, time, channel), using only `columns`."""
        import torch

        # One column at a time, because a float64 copy of all sources would take 2 GB.
        n_rows = 0
        total = 0.0
        total_of_squares = 0.0
        for column in columns.tolist():
            values = series[column].double()
            n_rows += values.shape[0]
            total = total + values.sum(0)
            total_of_squares = total_of_squares + (values**2).sum(0)
        mean = total / n_rows
        std = (total_of_squares / n_rows - mean**2).clamp_min(0).sqrt()
        std = torch.where(std < 1e-6, torch.ones_like(std), std)

        generator = step_generator(seed, SCALING_DRAW, series.device)
        windows = draw_windows(series, columns, 65536, horizon, generator, lookback=1)
        change = windows[:, 1:, TARGET_CHANNEL] - windows[:, :1, TARGET_CHANNEL]
        delta = change.square().mean().sqrt().clamp_min(1e-6)
        return cls(mean.float(), std.float(), delta, future_u)

    def state(self) -> dict[str, Any]:
        """Return the tensors needed to rebuild the scaler."""
        return {"mean": self.mean, "std": self.std, "delta": self.delta, "future_u": self.future_u}

    def features(self, lookback, covariates):
        r"""Return the network inputs.

        Parameters
        ----------
        lookback : Tensor of shape (..., 96, 5)
        covariates : Tensor of shape (..., horizon, 4) or None

        Returns
        -------
        past : Tensor of shape (..., 96, 6)
        future : Tensor of shape (..., horizon, 4) or None
        """
        import torch

        scaled = (lookback - self.mean) / self.std
        temperature = lookback[..., TARGET_CHANNEL]
        change = (temperature - temperature[..., -1:]) / self.delta
        past = torch.cat([scaled[..., COVARIATE_CHANNELS], scaled[..., [TARGET_CHANNEL]], change.unsqueeze(-1)], dim=-1)
        if covariates is None:
            return past, None
        future = (covariates - self.mean[COVARIATE_CHANNELS]) / self.std[COVARIATE_CHANNELS]
        if not self.future_u:
            future = torch.cat([future[..., :-1], torch.zeros_like(future[..., -1:])], dim=-1)  # u is last
        return past, future


def draw_windows(series, columns, n: int, horizon: int, generator, lookback: int = LOOKBACK):
    """Draw `n` windows uniformly over `columns` and start times; returns (n, lookback + horizon, channels)."""
    import torch

    length = lookback + horizon
    device = series.device
    col = columns[torch.randint(len(columns), (n,), generator=generator, device=device)]
    start = torch.randint(series.shape[1] - length + 1, (n,), generator=generator, device=device)
    rows = start[:, None] + torch.arange(length, device=device)
    return series[col[:, None], rows]


def windows_of_every_building(series, starts, length: int):
    """Cut windows at the same start times from every building: (building, start, length, channel)."""
    import torch

    building = torch.arange(series.shape[0], device=series.device)[:, None, None]
    rows = starts[:, None] + torch.arange(length, device=series.device)
    return series[building, rows]


def split_copies(params, windows, windows_per_pass: int):
    """Yield the stacked parameters and windows of as many copies at a time as fit in one pass."""
    size = max(1, windows_per_pass // windows.shape[1])
    for start in range(0, windows.shape[0], size):
        part = slice(start, start + size)
        yield {name: value[part] for name, value in params.items()}, windows[part]


def split_window(window, horizon: int):
    """Split (..., 96 + horizon, 5) windows into lookback, covariates (None for horizon 1) and target change."""
    lookback = window[..., :LOOKBACK, :]
    future = window[..., LOOKBACK:, :]
    change = future[..., TARGET_CHANNEL] - lookback[..., -1:, TARGET_CHANNEL]
    covariates = future[..., COVARIATE_CHANNELS] if horizon > 1 else None
    return lookback, covariates, change


def stacked_forward(network, params, past, future):
    r"""Run K copies of `network`, whose parameters are stacked in `params`, each on its own batch.

    Uses ``torch.func.vmap``, except for networks with ``vmap_supported = False``. Those (cuDNN LSTMs
    have no vmap rule) run one after the other; a hand-written batched recurrence was slower.
    """
    import torch

    def run_copy(copy_params, copy_past, copy_future):
        return torch.func.functional_call(network, copy_params, (copy_past, copy_future))

    if getattr(network, "vmap_supported", True):
        future_dim = None if future is None else 0
        return torch.func.vmap(run_copy, in_dims=(0, 0, future_dim))(params, past, future)

    # unbind, not indexing: the backward pass of value[i] would allocate all K copies for every i
    unstacked = {name: value.unbind(0) for name, value in params.items()}
    outputs = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")
        for i in range(len(past)):
            copy_params = {name: values[i] for name, values in unstacked.items()}
            outputs.append(run_copy(copy_params, past[i], None if future is None else future[i]))
    return torch.stack(outputs)


@dataclass(frozen=True)
class TrainingPart:
    """Place of the buildings that are fine-tuned together among all buildings (see `finetuning_plan`)."""

    index: int = 0
    count: int = 1
    earlier_errors: tuple[float, ...] = ()  # best held-out MAE of each building in the parts before

    def mean_error(self, errors) -> float:
        """Return the mean over the buildings of the parts before and those of this one, with these `errors`."""
        return float((sum(self.earlier_errors) + errors.sum()) / (len(self.earlier_errors) + len(errors)))


def finetuning_plan(
    n_parameters: int, bytes_per_window: float, copies: int, windows_per_pass: int
) -> tuple[list[slice], int]:
    r"""Divide fine-tuning so that it fits into the GPU memory.

    The plan depends only on the arguments, never on the memory that happens to be free, so that a
    repeated or resumed run does the same computations.

    Parameters
    ----------
    n_parameters : int
        Parameters of one copy of the network.
    bytes_per_window : float
        Memory that a training pass needs per window (see `WindowedNeuralModel.bytes_per_window`).
    copies : int
        Buildings to fine-tune.
    windows_per_pass : int
        Largest number of windows in one pass; the plan may lower it.

    Returns
    -------
    parts : list of slice
        Buildings that are fine-tuned together. A single part if all copies fit.
    windows_per_pass : int
        The given number, halved until a pass fits next to the parameters.
    """
    bytes_per_copy = n_parameters * BYTES_PER_PARAMETER
    copies_that_fit = max(1, int(FINETUNE_PARAMETER_MEMORY // bytes_per_copy))
    n_parts = -(-copies // copies_that_fit)
    parts = [slice(int(part[0]), int(part[-1]) + 1) for part in np.array_split(np.arange(copies), n_parts)]
    largest = max(part.stop - part.start for part in parts)
    memory = FINETUNE_MEMORY - largest * bytes_per_copy
    while windows_per_pass > 1 and windows_per_pass * bytes_per_window > memory:
        windows_per_pass //= 2
    return parts, windows_per_pass


# ----------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------
class WindowedNeuralModel:
    r"""Base class of the generalized LSTM, Transformer and TiDE.

    Subclasses set `architecture_keys` (config keys that define the network) and implement
    `build_network(architecture, horizon)` and `bytes_per_window(architecture, horizon)`. The network
    takes ``(past, future)``, of shapes (B, 96, 6) and (B, horizon, 4) or None, and returns
    (B, horizon) scaled temperature changes.

    Config (``model:``): ``learning_rate`` and ``batch_size`` for both kinds of group, plus any key of
    the defaults above. Zero-shot groups also need the architecture keys; ``future_u: false`` pretrains
    without the control signal of the forecast period. Few-shot groups take the architecture, the
    scaling, ``future_u`` and the initial parameters from ``pretrained.pt`` in the zero-shot group's
    checkpoint directory (``FitGroup.zero_shot_dir``); ``windows_per_pass`` limits their GPU memory.
    """

    setting_independent = False
    fit_each_pair = True
    needs_zero_shot_checkpoint = True
    architecture_keys: tuple[str, ...] = ()

    def __init__(self, config: dict, group):
        self.group = group
        self.horizon = int(group.horizon)
        self.device = get_device()
        self.settings = dict(config["model"])
        self.log: dict[str, Any] = {}
        self.network = None
        self.scaler = None
        self.stacked = None  # few-shot: parameters with a leading building axis
        self.windows_per_pass = int(self.settings.get("windows_per_pass", DEFAULT_WINDOWS_PER_PASS))

    def build_network(self, architecture: dict[str, Any], horizon: int):
        """Return the untrained ``torch.nn.Module``."""
        raise NotImplementedError

    @staticmethod
    def bytes_per_window(architecture: dict[str, Any], horizon: int) -> float:
        """Return the measured GPU memory that a training pass (forward and backward) needs per window."""
        raise NotImplementedError

    def fit(self, train_data: list[np.ndarray]) -> None:
        """Pretrain on the sources, or fine-tune one copy of the zero-shot network per target building."""
        work_dir = Path(self.group.checkpoint_dir)
        try:
            if self.group.few_shot:
                self._load_zero_shot(train_data[0])
                self._finetune(train_data[1], work_dir)
            else:
                self._pretrain(train_data[0], work_dir)
        except trial_control.TrialStopped as stopped:
            self.log["stopped"] = {"outcome": stopped.outcome, "reason": str(stopped)}
            raise
        finally:
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / "fit_log.json").write_text(json.dumps(self.log, indent=1))

    def _hyperparameters(self, defaults: dict[str, Any]) -> dict[str, Any]:
        """Return the settings that determine the fit: the defaults, overridden by the config."""
        hp = {**TRAINING_DEFAULTS, **defaults}
        for key, default in hp.items():
            hp[key] = self.settings.get(key, default)
        for key in ("learning_rate", "batch_size"):
            hp[key] = self.settings[key]
        # These two do not affect the fit, so they are not part of a checkpoint's signature.
        self.predict_batch = hp.pop("predict_batch")
        self.checkpoint_seconds = hp.pop("checkpoint_seconds")
        return hp

    # -- pretraining ---------------------------------------------------------------------
    def _pretrain(self, sources: np.ndarray, work_dir: Path) -> None:
        """Train the network on the sources, or load it if this was already done."""
        hp = self._hyperparameters(PRETRAIN_DEFAULTS)
        identity = {
            "model": type(self).__name__,
            "horizon": self.horizon,
            "data": fingerprint(sources),
            "architecture": {key: self.settings[key] for key in self.architecture_keys},
        }
        sig = signature({**identity, "training": hp})
        seed_everything(hp["seed"])
        finished_path = work_dir / "pretrained.pt"
        finished = load_state(finished_path, sig, self.device)
        if finished is None:
            state_path = work_dir / "pretrain_state.pt"
            network, log = self._train_on_sources(sources, identity["architecture"], hp, state_path, sig)
            finished = {**identity, "signature": sig, "network": network, "scaler": self.scaler.state(), "log": log}
            save_atomic(finished, finished_path)
            state_path.unlink(missing_ok=True)
        else:
            print(f"[pretrain] already finished: {finished_path}", flush=True)
        self._use_pretrained(finished)
        self.log["pretrain"] = finished["log"]

    def _train_on_sources(self, sources, architecture, hp, state_path: Path, sig: str):
        """Run the training loop; returns the best network's state dictionary and the log."""
        import torch

        begin = time.time()
        seed, horizon, device = hp["seed"], self.horizon, self.device
        self.network = self.build_network(architecture, horizon).to(device)
        held_out = holdout_columns(sources.shape[1], hp["holdout_fraction"], seed)
        train_columns = torch.from_numpy(np.flatnonzero(~held_out)).to(device)
        held_columns = torch.from_numpy(np.flatnonzero(held_out)).to(device)
        series = series_on_device(sources, device)
        self.scaler = Scaler.from_windows(series, train_columns, horizon, seed, hp["future_u"])
        held_windows = draw_windows(
            series, held_columns, hp["holdout_windows"], horizon, step_generator(seed, HOLDOUT_DRAW, device)
        )
        persistence = float(split_window(held_windows, horizon)[2].abs().mean())
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"]
        )

        run = {
            "step": 0,
            "best": self._eval_network(held_windows),
            "best_network": copy_tensors(self.network.state_dict()),
            "stale": 0,  # evaluations since the best one
            "history": [],
            "elapsed": 0.0,
        }
        state = load_state(state_path, sig, device)
        if state is not None:
            self.network.load_state_dict(state["network"])
            optimizer.load_state_dict(state["optimizer"])
            run = state["run"]
            print(f"[pretrain] resuming at step {run['step']}", flush=True)
        earlier = run["elapsed"]

        def goes_on() -> bool:
            return run["step"] < hp["max_steps"] and run["stale"] < hp["patience"]

        def summary() -> dict[str, Any]:
            return {
                "seconds": run["elapsed"],
                "steps": run["step"],
                "best_heldout_mae": run["best"],
                "persistence_heldout_mae": persistence,
                "history": run["history"],
            }

        control = trial_control.current()
        control.begin(hp["max_steps"])
        saved = time.time()
        loss_sum = torch.zeros((), device=device)
        while goes_on():
            control.check_time()
            generator = step_generator(seed, run["step"], device)
            window = draw_windows(series, train_columns, hp["batch_size"], horizon, generator)
            set_learning_rate(optimizer, run["step"], hp)
            loss_sum += self._pretrain_step(window, optimizer, hp["grad_clip"])
            run["step"] += 1
            if run["step"] % hp["eval_every"] != 0 and run["step"] != hp["max_steps"]:
                continue

            mean_loss = float(loss_sum) / hp["eval_every"]  # waits for the GPU, so that the time below is right
            eval_begin = time.time()
            mae = self._eval_network(held_windows)
            seconds_per_forecast = (time.time() - eval_begin) / len(held_windows)
            run["history"].append([run["step"], mean_loss, mae])
            loss_sum.zero_()
            if mae < run["best"]:  # False for NaN, so a diverged network is never kept
                run["best"] = mae
                run["best_network"] = copy_tensors(self.network.state_dict())
                run["stale"] = 0
            else:
                run["stale"] += 1
            run["elapsed"] = earlier + time.time() - begin
            print(
                f"[pretrain] step {run['step']}/{hp['max_steps']} loss {run['history'][-1][1]:.4f} "
                f"held-out MAE {mae:.4f} K (persistence {persistence:.4f}) {run['elapsed']:.0f}s",
                flush=True,
            )
            self.log["pretrain"] = summary()  # kept if the trial is stopped
            if goes_on():
                control.report(run["step"], run["best"], seconds_per_forecast)
            if time.time() - saved >= self.checkpoint_seconds:
                state = {"network": self.network.state_dict(), "optimizer": optimizer.state_dict(), "run": run}
                save_atomic({"signature": sig, **state}, state_path)
                saved = time.time()

        control.finish(run["best"])
        return run["best_network"], summary()

    def _pretrain_step(self, window, optimizer, grad_clip: float):
        """Take one optimizer step on a batch of windows; returns the loss."""
        import torch

        lookback, covariates, change = split_window(window, self.horizon)
        output = self.network(*self.scaler.features(lookback, covariates))
        loss = (output - change / self.scaler.delta).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), grad_clip)
        optimizer.step()
        return loss.detach()

    def _eval_network(self, windows) -> float:
        """Return the MAE in K of the current network on `windows`."""
        import torch

        error = torch.zeros((), device=self.device, dtype=torch.float64)
        self.network.eval()
        with torch.no_grad():
            for part in windows.split(self.predict_batch):
                lookback, covariates, change = split_window(part, self.horizon)
                output = self.network(*self.scaler.features(lookback, covariates)) * self.scaler.delta
                error += (output - change).abs().sum()
        self.network.train()
        return float(error / (windows.shape[0] * self.horizon))

    def _use_pretrained(self, state: dict[str, Any]) -> None:
        """Rebuild the network and scaler of a finished pretraining."""
        self.architecture = state["architecture"]
        self.network = self.build_network(self.architecture, self.horizon).to(self.device)
        self.network.load_state_dict(state["network"])
        self.scaler = Scaler(**state["scaler"])
        self.log["parameters"] = sum(p.numel() for p in self.network.parameters())

    # -- fine-tuning ---------------------------------------------------------------------
    def _load_zero_shot(self, sources: np.ndarray) -> None:
        """Load the zero-shot network to fine-tune, and check that it belongs to this run."""
        import torch

        if self.group.zero_shot_dir is None:
            raise FileNotFoundError(
                f"{self.group.name} fine-tunes the zero-shot {type(self).__name__} with horizon {self.horizon}, but "
                "none was found. Tune or fit that zero-shot group first, or set model.zero_shot_checkpoint_dir."
            )
        path = Path(self.group.zero_shot_dir) / "pretrained.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist: the zero-shot fit has not finished")
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["model"] != type(self).__name__ or state["horizon"] != self.horizon:
            raise ValueError(f"{path} holds {state['model']} with horizon {state['horizon']}")
        if state["data"] != fingerprint(sources):
            # For example a tuning checkpoint, trained on a subset of the buildings, in a full run
            raise ValueError(f"{path} was pretrained on other source data than this run's")
        self._use_pretrained(state)
        self.zero_shot_signature = state["signature"]

    def _finetune(self, targets: np.ndarray, work_dir: Path) -> None:
        """Fine-tune one copy of the network per target building, or load them if this was already done."""
        hp = self._hyperparameters(FINETUNE_DEFAULTS)
        parts, self.windows_per_pass = finetuning_plan(
            self.log["parameters"],
            self.bytes_per_window(self.architecture, self.horizon),
            targets.shape[1],
            self.windows_per_pass,
        )
        identity = {"pretrained": self.zero_shot_signature, "training": hp, "data": fingerprint(targets)}
        # These two only if they differ from the defaults, so that checkpoints from before they existed stay valid
        if self.windows_per_pass != DEFAULT_WINDOWS_PER_PASS:
            identity["windows_per_pass"] = self.windows_per_pass
        if len(parts) > 1:
            identity["parts"] = len(parts)
        sig = signature(identity)
        seed_everything(hp["seed"])
        finished_path = work_dir / "finetuned.pt"
        finished = load_state(finished_path, sig, self.device)
        part_paths = []
        if len(parts) > 1:
            part_paths = [work_dir / f"finetuned_part{i}of{len(parts)}.pt" for i in range(len(parts))]
        state_path = work_dir / "finetune_state.pt"
        if finished is None:
            if part_paths:
                params, log = self._finetune_in_parts(targets, parts, part_paths, hp, sig)
            else:
                params, log, _ = self._train_on_targets(targets, hp, state_path, sig, TrainingPart())
            finished = {"signature": sig, "params": params, "log": log}
            save_atomic(finished, finished_path)
        else:
            print(f"[finetune] already finished: {finished_path}", flush=True)
        for path in (state_path, *part_paths):
            path.unlink(missing_ok=True)
        self.stacked = finished["params"]
        self.log["finetune"] = finished["log"]

    def _finetune_in_parts(
        self, targets: np.ndarray, parts: list[slice], paths: list[Path], hp: dict[str, Any], sig: str
    ):
        """Fine-tune the buildings in `parts` one part after another; returns the parameters of all, and the log.

        A finished part waits in its file of `paths`, so that the GPU memory is free for the next one.
        """
        import torch

        logs, errors = [], []
        for index, (columns, path) in enumerate(zip(parts, paths)):
            state_path = path.with_name(path.name.replace("finetuned", "finetune_state"))
            finished = load_state(path, sig, "cpu")
            if finished is None:
                print(f"[finetune] part {index + 1} of {len(parts)}: buildings {columns.start} to {columns.stop - 1}")
                place = TrainingPart(index, len(parts), tuple(errors))
                params, log, best = self._train_on_targets(targets[:, columns], hp, state_path, sig, place)
                finished = {"signature": sig, "params": params, "log": log, "best": best.cpu()}
                save_atomic(finished, path)
                del params
            state_path.unlink(missing_ok=True)
            logs.append(finished["log"])
            errors += finished["best"].tolist()
            del finished
            torch.cuda.empty_cache()

        stacked = {
            name: torch.empty((targets.shape[1], *value.shape), dtype=value.dtype, device=self.device)
            for name, value in self.network.named_parameters()
        }
        for path, columns in zip(paths, parts):
            params = load_state(path, sig, self.device)["params"]
            for name, value in params.items():
                stacked[name][columns] = value
            del params
        copies = [log["copies"] for log in logs]
        log = {
            "seconds": sum(log["seconds"] for log in logs),
            "steps": max(log["steps"] for log in logs),
            "copies": sum(copies),
            "heldout_mae_before": float(np.average([log["heldout_mae_before"] for log in logs], weights=copies)),
            "heldout_mae_after": float(np.average([log["heldout_mae_after"] for log in logs], weights=copies)),
            "parts": logs,
        }
        return stacked, log

    def _train_on_targets(self, targets, hp, state_path: Path, sig: str, part: TrainingPart):
        """Run the training loop of all copies; returns their best parameters, the log and their best held-out MAEs."""
        import torch

        begin = time.time()
        copies, device = targets.shape[1], self.device
        length = LOOKBACK + self.horizon
        series = series_on_device(targets, device)

        # Training windows end before the held-out rows; held-out windows forecast only those rows.
        first_held_row = targets.shape[0] - hp["holdout_rows"]
        n_starts = first_held_row - length + 1
        if n_starts < 1:
            raise ValueError(f"{targets.shape[0]} target rows are too few to hold out {hp['holdout_rows']}")
        held_starts = torch.linspace(
            first_held_row - LOOKBACK, targets.shape[0] - length, hp["holdout_windows"], device=device
        )
        held_windows = windows_of_every_building(series, held_starts.round().long(), length)

        params = {}
        for name, value in self.network.named_parameters():
            one_per_copy = value.detach().unsqueeze(0).repeat(copies, *[1] * value.dim())
            params[name] = one_per_copy.requires_grad_()
        optimizer = torch.optim.AdamW(params.values(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])

        before = self._eval_copies(params, held_windows)
        heldout_mae_before = float(before.mean())
        run = {
            "step": 0,
            "best": before,  # per copy, as is `stale`: every copy has its own early stopping
            "best_params": copy_tensors(params),
            "stale": torch.zeros(copies, dtype=torch.long, device=device),
            "history": [[0, heldout_mae_before]],
            "elapsed": 0.0,
        }
        state = load_state(state_path, sig, device)
        if state is not None:
            with torch.no_grad():
                for name, value in params.items():
                    value.copy_(state["params"][name])
            optimizer.load_state_dict(state["optimizer"])
            run = state["run"]
            print(f"[finetune] resuming at step {run['step']}", flush=True)
        earlier = run["elapsed"]

        def goes_on() -> bool:
            return run["step"] < hp["max_steps"] and bool((run["stale"] < hp["patience"]).any())

        def summary() -> dict[str, Any]:
            return {
                "seconds": run["elapsed"],
                "steps": run["step"],
                "copies": copies,
                "heldout_mae_before": heldout_mae_before,
                "heldout_mae_after": float(run["best"].mean()),
                "history": run["history"],
            }

        # Progress counts the steps of all parts. The reported error is that of the buildings trained so far.
        control = trial_control.current()
        earlier_steps, is_last = part.index * hp["max_steps"], part.index == part.count - 1
        control.begin(part.count * hp["max_steps"])
        seconds_per_forecast = 0.0
        saved = time.time()
        while goes_on():
            control.check_time()
            # All buildings use the same start times, so the draw does not depend on the sharding.
            generator = step_generator(hp["seed"], run["step"], device)
            starts = torch.randint(n_starts, (hp["batch_size"],), generator=generator, device=device)
            set_learning_rate(optimizer, run["step"], hp)
            self._finetune_step(params, windows_of_every_building(series, starts, length), optimizer, hp["grad_clip"])
            run["step"] += 1
            if run["step"] % hp["eval_every"] != 0 and run["step"] != hp["max_steps"]:
                continue

            eval_begin = time.time()
            mae = self._eval_copies(params, held_windows)
            improved = (mae < run["best"]) & (run["stale"] < hp["patience"])
            run["best"] = torch.where(improved, mae, run["best"])
            run["stale"] = torch.where(improved, 0, run["stale"] + 1)
            for name, value in params.items():
                run["best_params"][name][improved] = value.detach()[improved]
            run["history"].append([run["step"], float(run["best"].mean())])
            seconds_per_forecast = (time.time() - eval_begin) / (copies * len(held_starts))
            run["elapsed"] = earlier + time.time() - begin
            print(
                f"[finetune] step {run['step']}/{hp['max_steps']} held-out MAE now {float(mae.mean()):.4f}, "
                f"best per building {float(run['best'].mean()):.4f}, before {heldout_mae_before:.4f} K; "
                f"{int(improved.sum())}/{copies} improved; {run['elapsed']:.0f}s",
                flush=True,
            )
            self.log["finetune"] = summary()  # kept if the trial is stopped
            if goes_on():
                control.report(earlier_steps + run["step"], part.mean_error(run["best"]), seconds_per_forecast)
            if time.time() - saved >= self.checkpoint_seconds:
                state = {"params": copy_tensors(params), "optimizer": optimizer.state_dict(), "run": run}
                save_atomic({"signature": sig, **state}, state_path)
                saved = time.time()

        if is_last:
            control.finish(part.mean_error(run["best"]))
        else:
            # The other parts are still to come, even if this one ended before its last step
            control.report(earlier_steps + hp["max_steps"], part.mean_error(run["best"]), seconds_per_forecast)
        return run["best_params"], summary(), run["best"]

    def _finetune_step(self, params, windows, optimizer, grad_clip: float) -> None:
        """Take one optimizer step for every copy, each on its own `windows` (copies, batch, length, 5)."""
        optimizer.zero_grad(set_to_none=True)
        # The copies share no parameters, so backward passes over subsets of the copies add up.
        for part, window in split_copies(params, windows, self.windows_per_pass):
            lookback, covariates, change = split_window(window, self.horizon)
            output = stacked_forward(self.network, part, *self.scaler.features(lookback, covariates))
            loss_per_copy = (output - change / self.scaler.delta).abs().mean(dim=(1, 2))
            loss_per_copy.sum().backward()

        # Clip the gradient norm of each copy separately.
        squared_norm = sum(p.grad.flatten(1).square().sum(1) for p in params.values())
        scale = (grad_clip / (squared_norm.sqrt() + 1e-6)).clamp_max(1.0)
        for p in params.values():
            p.grad.mul_(scale.view(-1, *[1] * (p.dim() - 1)))
        optimizer.step()

    def _eval_copies(self, params, windows):
        """Return each copy's MAE in K on its own `windows` (copies, n, length, 5)."""
        import torch

        errors = []
        with torch.no_grad():
            for part, window in split_copies(params, windows, self.windows_per_pass):
                lookback, covariates, change = split_window(window, self.horizon)
                output = stacked_forward(self.network, part, *self.scaler.features(lookback, covariates))
                errors.append((output * self.scaler.delta - change).abs().mean(dim=(1, 2)))
        return torch.cat(errors)

    # -- prediction ----------------------------------------------------------------------
    def predict(self, lookback, covariates, buildings) -> np.ndarray:
        r"""Forecast the indoor temperature.

        Parameters
        ----------
        lookback : ndarray of shape (w, 96, b, 5)
        covariates : ndarray of shape (w, horizon, b, 4) or None
        buildings : ndarray of int, shape (b,)
            Column of each building in the target training data; selects the fine-tuned copy.

        Returns
        -------
        ndarray of shape (w, horizon, b), float32
            Indoor temperature in K.
        """
        self.network.eval()
        n_windows, _, n_buildings, _ = lookback.shape
        if self.stacked is not None:
            result = np.empty((n_windows, self.horizon, n_buildings), dtype=np.float32)
            for j, building in enumerate(buildings):
                self._load_copy(int(building))
                known = None if covariates is None else covariates[:, :, j]
                result[:, :, j] = self._predict_windows(lookback[:, :, j], known)
            return result

        # One network for all buildings: treat every (window, building) as a window of its own.
        n = n_windows * n_buildings
        lookback = lookback.transpose(0, 2, 1, 3).reshape(n, LOOKBACK, -1)
        if covariates is not None:
            covariates = covariates.transpose(0, 2, 1, 3).reshape(n, self.horizon, -1)
        forecast = self._predict_windows(lookback, covariates)
        return forecast.reshape(n_windows, n_buildings, self.horizon).transpose(0, 2, 1)

    def _load_copy(self, building: int) -> None:
        """Put one building's fine-tuned parameters into the network."""
        import torch

        with torch.no_grad():
            for name, value in self.network.named_parameters():
                value.copy_(self.stacked[name][building])

    def _predict_windows(self, lookback: np.ndarray, covariates: np.ndarray | None) -> np.ndarray:
        """Forecast (n, 96, 5) windows with the current network; returns (n, horizon)."""
        import torch

        forecasts = []
        with torch.no_grad():
            for start in range(0, len(lookback), self.predict_batch):
                batch = slice(start, start + self.predict_batch)
                past = torch.tensor(lookback[batch], dtype=torch.float32).to(self.device)
                known = None
                if covariates is not None:
                    known = torch.tensor(covariates[batch], dtype=torch.float32).to(self.device)
                change = self.network(*self.scaler.features(past, known)) * self.scaler.delta
                forecasts.append((past[:, -1:, TARGET_CHANNEL] + change).cpu().numpy())
        return np.concatenate(forecasts)
