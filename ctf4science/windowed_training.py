r"""Shared training procedure for neural networks that forecast windows of the buildings dataset.

`WindowedNeuralModel` implements the model interface of the windowed runner (``fit`` and
``predict``) for any network that maps a lookback window and, optionally, known future
covariates to the change of the indoor temperature. A model folder subclasses it and only
defines the network (see `models/generalized_lstm`, `models/generalized_transformer` and
`models/tide`).

Zero-shot groups pretrain one network on windows drawn from all source buildings. Few-shot
groups load that network and fine-tune one copy per target building, all copies in the same
optimizer step (their parameters are stacked along a leading axis).

PyTorch is not a dependency of ``ctf4science``, so it is imported inside the functions.
"""

import hashlib
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

LOOKBACK = 96
TARGET_CHANNEL = 3
COVARIATE_CHANNELS = [0, 1, 2, 4]  # diffuse solar, direct solar, outdoor temperature, u
N_PAST_FEATURES = 6  # the 4 covariates, the indoor temperature, its difference from the last seen value
N_FUTURE_FEATURES = 4

# Fixed training parameters. A config may override any of them under ``model:``.
TRAINING_DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "loss": "mae",
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "source_excitations": 3,  # columns i, i + n/3 and i + 2n/3 of the sources are the same building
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
    "max_windows_per_pass": 4096,  # copies x batch size in one backward pass (memory limit)
}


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
    """Seed Python-independent sources of randomness and ask cuDNN for deterministic kernels."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic cuDNN LSTMs
    np.random.seed(seed)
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
        raise ValueError(f"{path} belongs to other settings or data; use a new run ID or --restart")
    return state


def elementwise_loss(error, kind: str):
    """Return the ``mse`` or ``mae`` loss of each forecast value, given the scaled error."""
    if kind == "mse":
        return error.square()
    if kind == "mae":
        return error.abs()
    raise ValueError(f"model.loss must be 'mse' or 'mae', got {kind!r}")


def learning_rate_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up followed by cosine decay to 1% of the peak."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.01 + 0.99 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))


def holdout_columns(n_columns: int, excitations: int, fraction: float, seed: int) -> np.ndarray:
    r"""Choose the source columns kept for early stopping, whole buildings at a time.

    The source columns are `excitations` blocks (PI, PRBS, ramp) of the same buildings in the same
    order, also in the tuning subset: with n columns, i, i + n/3 and i + 2n/3 are one building.

    Returns
    -------
    ndarray of bool, shape (n_columns,)
        True for held-out columns. A building is held out in all its excitations or in none.

    Raises
    ------
    ValueError
        If the columns do not divide into blocks of at least 2 buildings.
    """
    if n_columns % excitations or n_columns < 2 * excitations:
        raise ValueError(
            f"{n_columns} source columns are not {excitations} blocks of the same (at least 2) buildings, so no whole "
            "building can be held out for early stopping"
        )
    n_buildings = n_columns // excitations
    n_hold = min(n_buildings - 1, max(1, round(fraction * n_buildings)))
    mask = np.zeros(n_buildings, dtype=bool)
    mask[np.random.default_rng(seed).permutation(n_buildings)[:n_hold]] = True
    return np.tile(mask, excitations)


class Scaler:
    r"""Input and output scaling, from training data only.

    Inputs are z-scored per channel over all training columns. The network's output, the change
    from the last seen indoor temperature, is divided by the root mean square of that change. With
    ``future_u=False``, the control signal of the forecast period is replaced by 0. The setting is
    saved with the network, so fine-tuning and prediction follow it.
    """

    def __init__(self, mean, std, delta, future_u: bool = True):
        self.mean, self.std, self.delta, self.future_u = mean, std, delta, future_u

    @classmethod
    def from_windows(cls, series, columns, horizon: int, seed: int, future_u: bool = True) -> "Scaler":
        """Compute the scaling from `series` (building, time, channel), using only `columns`."""
        import torch

        # One column at a time in float64: about 35k rows each, so memory stays small.
        count, total, square = 0, 0.0, 0.0
        for c in columns.tolist():
            x = series[c].double()
            count, total, square = count + x.shape[0], total + x.sum(0), square + (x**2).sum(0)
        mean = total / count
        std = (square / count - mean**2).clamp_min(0).sqrt()
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        windows = draw_windows(series, columns, 65536, horizon, step_generator(seed, -1 % 2**31, series.device), 1)
        change = windows[:, 1:, TARGET_CHANNEL] - windows[:, :1, TARGET_CHANNEL]
        return cls(mean.float(), std.float(), change.square().mean().sqrt().clamp_min(1e-6), future_u)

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
        past = torch.cat(
            [scaled[..., COVARIATE_CHANNELS], scaled[..., [TARGET_CHANNEL]], change.unsqueeze(-1)], dim=-1
        )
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


def split_window(window, horizon: int):
    """Split (..., 96 + horizon, 5) windows into lookback, covariates (None for horizon 1) and target change."""
    lookback = window[..., :LOOKBACK, :]
    future = window[..., LOOKBACK:, :]
    change = future[..., TARGET_CHANNEL] - lookback[..., -1:, TARGET_CHANNEL]
    return lookback, (future[..., COVARIATE_CHANNELS] if horizon > 1 else None), change


def stacked_forward(network, params, past, future):
    r"""Run K copies of `network`, whose parameters are stacked in `params`, each on its own batch.

    Uses ``torch.func.vmap``, except for networks with ``vmap_supported = False``. Those (cuDNN LSTMs
    have no vmap rule) run one after the other; a hand-written batched recurrence was slower.
    """
    import torch

    def single(p, x, z):
        return torch.func.functional_call(network, p, (x, z))

    if getattr(network, "vmap_supported", True):
        return torch.func.vmap(single, in_dims=(0, 0, None if future is None else 0))(params, past, future)
    # unbind, not indexing: the backward pass of v[i] would allocate all K copies for every i
    copies = zip(*(v.unbind(0) for v in params.values()))
    futures = [None] * len(past) if future is None else future
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")
        return torch.stack([single(dict(zip(params, p)), x, z) for p, x, z in zip(copies, past, futures)])


# ----------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------
class WindowedNeuralModel:
    r"""Base class of the generalized LSTM, Transformer and TiDE.

    Subclasses set `architecture_keys` (config keys that define the network) and implement
    `build_network(architecture, horizon)`. The network takes ``(past, future)``, of shapes
    (B, 96, 6) and (B, horizon, 4) or None, and returns (B, horizon) scaled temperature changes.

    Config (``model:``): ``learning_rate`` and ``batch_size`` for both kinds of group, plus any key of
    the defaults above. Zero-shot groups also need the architecture keys; ``future_u: false`` pretrains
    without the control signal of the forecast period. Few-shot groups take the architecture, the
    scaling, ``future_u`` and the initial parameters from ``pretrained.pt`` in the zero-shot group's
    checkpoint directory (``FitGroup.zero_shot_dir``).
    """

    setting_independent = False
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

    def build_network(self, architecture: dict[str, Any], horizon: int):
        """Return the untrained ``torch.nn.Module``."""
        raise NotImplementedError

    # -- fit -----------------------------------------------------------------------------
    def fit(self, train_data: list[np.ndarray]) -> None:
        """Pretrain on the sources, or fine-tune one copy of the zero-shot network per target building."""
        work_dir = Path(self.group.checkpoint_dir)
        if self.group.few_shot:
            self._load_zero_shot(train_data[0])
            self._finetune(train_data[1], work_dir)
        else:
            self._pretrain(train_data[0], work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "fit_log.json").write_text(json.dumps(self.log, indent=1))

    def _hyperparameters(self, defaults: dict[str, Any]) -> dict[str, Any]:
        """Return the defaults, overridden by the config, with the learning rate and batch size."""
        hp = {**TRAINING_DEFAULTS, **defaults}
        hp.update({k: self.settings[k] for k in hp if k in self.settings})
        hp.update({k: self.settings[k] for k in ("learning_rate", "batch_size")})
        self.predict_batch = int(hp.pop("predict_batch"))  # these two do not affect the fit
        self.checkpoint_seconds = float(hp.pop("checkpoint_seconds"))
        return hp

    def _restore(self, state: dict[str, Any]) -> None:
        """Rebuild the network and scaler of a finished pretraining."""
        self.network = self.build_network(state["architecture"], self.horizon).to(self.device)
        self.network.load_state_dict(state["network"])
        self.scaler = Scaler(**state["scaler"])
        self.pretrained_signature = state["signature"]
        self.log["parameters"] = sum(p.numel() for p in self.network.parameters())

    def _load_zero_shot(self, sources: np.ndarray) -> None:
        import torch

        folder = getattr(self.group, "zero_shot_dir", None)
        if folder is None:
            raise FileNotFoundError(
                f"{self.group.name} fine-tunes the zero-shot {type(self).__name__} with horizon {self.horizon}, but "
                "none was found. Tune or fit that zero-shot group first, or set model.zero_shot_checkpoint_dir."
            )
        path = Path(folder) / "pretrained.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist: the zero-shot fit has not finished")
        state = torch.load(path, map_location=self.device, weights_only=True)
        if (state["model"], state["horizon"]) != (type(self).__name__, self.horizon):
            raise ValueError(f"{path} holds {state['model']} with horizon {state['horizon']}")
        if state["data"] != fingerprint(sources):
            # For example a tuning checkpoint, trained on a subset of the buildings, in a full run
            raise ValueError(f"{path} was pretrained on other source data than this run's")
        self._restore(state)

    def _pretrain(self, sources: np.ndarray, work_dir: Path) -> None:
        import torch

        hp = self._hyperparameters(PRETRAIN_DEFAULTS)
        architecture = {k: self.settings[k] for k in self.architecture_keys}
        identity = {"model": type(self).__name__, "horizon": self.horizon, "data": fingerprint(sources)}
        sig = signature({**identity, "architecture": architecture, "training": hp})
        finished, state_path = work_dir / "pretrained.pt", work_dir / "pretrain_state.pt"
        seed = int(hp["seed"])
        seed_everything(seed)
        done = load_state(finished, sig, self.device)
        if done is not None:
            print(f"[windowed_training] pretraining already finished: {finished}", flush=True)
            self._restore(done)
            self.log["pretrain"] = done["log"]
            return
        self.network = self.build_network(architecture, self.horizon).to(self.device)

        begin = time.time()
        held = holdout_columns(sources.shape[1], int(hp["source_excitations"]), hp["holdout_fraction"], seed)
        train_columns = torch.from_numpy(np.flatnonzero(~held)).to(self.device)
        held_columns = torch.from_numpy(np.flatnonzero(held)).to(self.device)
        series = torch.tensor(sources).to(self.device).transpose(0, 1).contiguous()
        self.scaler = Scaler.from_windows(series, train_columns, self.horizon, seed, bool(hp["future_u"]))
        # Fixed early-stopping windows; -2 keeps their draw apart from every training step's.
        eval_windows = draw_windows(
            series, held_columns, int(hp["holdout_windows"]), self.horizon, step_generator(seed, 2**31 - 2, self.device)
        )
        persistence = float(split_window(eval_windows, self.horizon)[2].abs().mean())
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"]
        )
        start_step, best, stale, history, elapsed = 0, self._eval_network(eval_windows), 0, [], 0.0
        best_state = {k: v.detach().clone() for k, v in self.network.state_dict().items()}
        state = load_state(state_path, sig, self.device)
        if state is not None:
            self.network.load_state_dict(state["network"])
            optimizer.load_state_dict(state["optimizer"])
            best_state, best, stale = state["best_state"], state["best"], state["stale"]
            start_step, history, elapsed = state["step"], state["history"], state["elapsed"]
            print(f"[windowed_training] resuming pretraining at step {start_step}", flush=True)

        total, every, batch = int(hp["max_steps"]), int(hp["eval_every"]), int(hp["batch_size"])
        step, saved = start_step, time.time()
        running = torch.zeros((), device=self.device)
        while step < total and stale < hp["patience"]:
            window = draw_windows(series, train_columns, batch, self.horizon, step_generator(seed, step, self.device))
            lookback, covariates, change = split_window(window, self.horizon)
            for g in optimizer.param_groups:
                g["lr"] = hp["learning_rate"] * learning_rate_factor(step, int(hp["warmup_steps"]), total)
            output = self.network(*self.scaler.features(lookback, covariates))
            loss = elementwise_loss(output - change / self.scaler.delta, hp["loss"]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), hp["grad_clip"])
            optimizer.step()
            running += loss.detach()
            step += 1
            if step % every == 0 or step == total:
                mae = self._eval_network(eval_windows)
                history.append([step, float(running) / every, mae])
                running.zero_()
                if mae < best:  # False for NaN, so a diverged network is never kept
                    best, stale = mae, 0
                    best_state = {k: v.detach().clone() for k, v in self.network.state_dict().items()}
                else:
                    stale += 1
                print(
                    f"[pretrain] step {step}/{total} loss {history[-1][1]:.4f} held-out MAE {mae:.4f} K "
                    f"(persistence {persistence:.4f}) {time.time() - begin:.0f}s",
                    flush=True,
                )
                if time.time() - saved >= self.checkpoint_seconds:
                    save_atomic(
                        {
                            "signature": sig,
                            "network": self.network.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "best_state": best_state,
                            "best": best,
                            "stale": stale,
                            "step": step,
                            "history": history,
                            "elapsed": elapsed + time.time() - begin,
                        },
                        state_path,
                    )
                    saved = time.time()
        log = {
            "seconds": elapsed + time.time() - begin,
            "steps": step,
            "best_heldout_mae": best,
            "persistence_heldout_mae": persistence,
            "history": history,
        }
        self.log["pretrain"] = log
        state = {
            **identity,
            "signature": sig,
            "architecture": architecture,
            "network": best_state,
            "scaler": self.scaler.state(),
            "log": log,
        }
        save_atomic(state, finished)
        state_path.unlink(missing_ok=True)
        self._restore(state)

    def _eval_network(self, windows) -> float:
        """Return the MAE in K of the current network on `windows`."""
        import torch

        error = torch.zeros((), device=self.device, dtype=torch.float64)
        self.network.eval()
        with torch.no_grad():
            for chunk in windows.split(self.predict_batch):
                lookback, covariates, change = split_window(chunk, self.horizon)
                output = self.network(*self.scaler.features(lookback, covariates)) * self.scaler.delta
                error += (output - change).abs().sum()
        self.network.train()
        return float(error / (windows.shape[0] * self.horizon))

    def _finetune(self, targets: np.ndarray, work_dir: Path) -> None:
        import torch

        hp = self._hyperparameters(FINETUNE_DEFAULTS)
        seed = int(hp["seed"])
        sig = signature({"pretrained": self.pretrained_signature, "training": hp, "data": fingerprint(targets)})
        seed_everything(seed)
        finished, state_path = work_dir / "finetuned.pt", work_dir / "finetune_state.pt"
        done = load_state(finished, sig, self.device)
        if done is not None:
            print(f"[windowed_training] fine-tuning already finished: {finished}", flush=True)
            self.stacked = done["params"]
            self.log["finetune"] = done["log"]
            return
        begin = time.time()
        copies, horizon, length = targets.shape[1], self.horizon, LOOKBACK + self.horizon
        series = torch.tensor(targets).to(self.device).transpose(0, 1).contiguous()
        building = torch.arange(copies, device=self.device)[:, None, None]
        offsets = torch.arange(length, device=self.device)

        # Training windows end before the held-out rows; held-out windows forecast only those rows.
        split = targets.shape[0] - int(hp["holdout_rows"])
        n_starts = split - length + 1
        if n_starts < 1:
            raise ValueError(f"{targets.shape[0]} target rows are too few to hold out {hp['holdout_rows']}")
        first, last = split - LOOKBACK, targets.shape[0] - length
        eval_starts = torch.linspace(first, last, int(hp["holdout_windows"]), device=self.device).round().long()
        eval_windows = series[building, (eval_starts[:, None] + offsets).expand(copies, -1, -1)]

        params = {
            k: v.detach().unsqueeze(0).repeat(copies, *[1] * v.dim()).requires_grad_()
            for k, v in self.network.named_parameters()
        }
        optimizer = torch.optim.AdamW(params.values(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
        limit = int(hp["max_windows_per_pass"])
        best = self._eval_stacked(params, eval_windows, limit)
        initial = best.clone()
        best_params = {k: v.detach().clone() for k, v in params.items()}
        # Each copy has its own early stopping, so its result does not depend on which others are in the run.
        stale = torch.zeros(copies, dtype=torch.long, device=self.device)
        start_step, history, elapsed = 0, [[0, float(best.mean())]], 0.0
        state = load_state(state_path, sig, self.device)
        if state is not None:
            with torch.no_grad():
                for k, v in params.items():
                    v.copy_(state["params"][k])
            optimizer.load_state_dict(state["optimizer"])
            best, best_params, stale = state["best"], state["best_params"], state["stale"]
            start_step, history, elapsed = state["step"], state["history"], state["elapsed"]
            print(f"[windowed_training] resuming fine-tuning at step {start_step}", flush=True)

        total, every, batch = int(hp["max_steps"]), int(hp["eval_every"]), int(hp["batch_size"])
        chunk = max(1, limit // batch)
        step, saved = start_step, time.time()
        while step < total and bool((stale < hp["patience"]).any()):
            # All buildings use the same start times, so the draw does not depend on the sharding.
            generator = step_generator(seed, step, self.device)
            starts = torch.randint(n_starts, (batch, 1), generator=generator, device=self.device)
            window = series[building, starts + offsets]
            for g in optimizer.param_groups:
                g["lr"] = hp["learning_rate"] * learning_rate_factor(step, int(hp["warmup_steps"]), total)
            optimizer.zero_grad(set_to_none=True)
            # The copies share no parameters, so backward passes over subsets of copies add up exactly.
            for i in range(0, copies, chunk):
                part = {k: v[i : i + chunk] for k, v in params.items()}
                lookback, covariates, change = split_window(window[i : i + chunk], horizon)
                output = stacked_forward(self.network, part, *self.scaler.features(lookback, covariates))
                loss = elementwise_loss(output - change / self.scaler.delta, hp["loss"]).mean(dim=(1, 2)).sum()
                loss.backward()
            # Clip the gradient norm of each copy separately.
            norm = sum(p.grad.flatten(1).square().sum(1) for p in params.values()).sqrt()
            scale = (hp["grad_clip"] / (norm + 1e-6)).clamp_max(1.0)
            for p in params.values():
                p.grad.mul_(scale.view(-1, *[1] * (p.dim() - 1)))
            optimizer.step()
            step += 1
            if step % every == 0 or step == total:
                mae = self._eval_stacked(params, eval_windows, limit)
                improved = (mae < best) & (stale < hp["patience"])
                best = torch.where(improved, mae, best)
                for k, v in params.items():
                    best_params[k][improved] = v.detach()[improved]
                stale = torch.where(improved, 0, stale + 1)
                history.append([step, float(best.mean())])
                print(
                    f"[finetune] step {step}/{total} held-out MAE now {float(mae.mean()):.4f}, best per building "
                    f"{float(best.mean()):.4f}, before {float(initial.mean()):.4f} K; {int(improved.sum())}/{copies} "
                    f"improved; {time.time() - begin:.0f}s",
                    flush=True,
                )
                if time.time() - saved >= self.checkpoint_seconds:
                    save_atomic(
                        {
                            "signature": sig,
                            "params": {k: v.detach() for k, v in params.items()},
                            "optimizer": optimizer.state_dict(),
                            "best": best,
                            "best_params": best_params,
                            "stale": stale,
                            "step": step,
                            "history": history,
                            "elapsed": elapsed + time.time() - begin,
                        },
                        state_path,
                    )
                    saved = time.time()
        self.stacked = best_params
        log = {
            "seconds": elapsed + time.time() - begin,
            "steps": step,
            "copies": copies,
            "heldout_mae_before": float(initial.mean()),
            "heldout_mae_after": float(best.mean()),
            "history": history,
        }
        self.log["finetune"] = log
        save_atomic({"signature": sig, "params": best_params, "log": log}, finished)
        state_path.unlink(missing_ok=True)

    def _eval_stacked(self, params, windows, limit: int):
        """Return each copy's MAE in K on its own `windows` (copies, n, length, 5)."""
        import torch

        chunk = max(1, limit // windows.shape[1])
        parts = []
        with torch.no_grad():
            for i in range(0, windows.shape[0], chunk):
                part = {k: v[i : i + chunk] for k, v in params.items()}
                lookback, covariates, change = split_window(windows[i : i + chunk], self.horizon)
                output = stacked_forward(self.network, part, *self.scaler.features(lookback, covariates))
                parts.append((output * self.scaler.delta - change).abs().mean(dim=(1, 2)))
        return torch.cat(parts)

    # -- predict -------------------------------------------------------------------------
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
        import torch

        w, _, b, _ = lookback.shape
        result = np.empty((w, self.horizon, b), dtype=np.float32)
        if self.horizon == 1:
            covariates = None
        self.network.eval()
        if self.stacked is None:
            x = np.ascontiguousarray(lookback.transpose(0, 2, 1, 3)).reshape(w * b, LOOKBACK, -1)
            z = None
            if covariates is not None:
                z = np.ascontiguousarray(covariates.transpose(0, 2, 1, 3)).reshape(w * b, self.horizon, -1)
            result[:] = self._predict_flat(x, z).reshape(w, b, self.horizon).transpose(0, 2, 1)
            return result
        for j, building in enumerate(np.asarray(buildings)):
            with torch.no_grad():
                for k, p in self.network.named_parameters():
                    p.copy_(self.stacked[k][int(building)])
            z = None if covariates is None else covariates[:, :, j]
            result[:, :, j] = self._predict_flat(lookback[:, :, j], z)
        return result

    def _predict_flat(self, lookback: np.ndarray, covariates: np.ndarray | None) -> np.ndarray:
        """Forecast (n, 96, 5) windows with the current network; returns (n, horizon)."""
        import torch

        parts = []
        with torch.no_grad():
            for i in range(0, lookback.shape[0], self.predict_batch):
                x = torch.tensor(lookback[i : i + self.predict_batch], dtype=torch.float32).to(self.device)
                z = None
                if covariates is not None:
                    z = torch.tensor(covariates[i : i + self.predict_batch], dtype=torch.float32).to(self.device)
                change = self.network(*self.scaler.features(x, z)) * self.scaler.delta
                parts.append((x[:, -1:, TARGET_CHANNEL] + change).cpu().numpy())
        return np.concatenate(parts)
