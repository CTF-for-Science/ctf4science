"""TimesFM-2.5 for CTF4Buildings: pretrained, no training, covariates through a per-window regression.

TimesFM-2.5 has no covariate input. At horizon 96 this follows the package's
`forecast_with_covariates(xreg_mode="xreg + timesfm")`: a ridge regression of indoor temperature on
the four covariates is fitted on the 96 lookback steps, TimesFM forecasts what the regression leaves
over, and the regression evaluated on the future covariates is added back. One departure: standardised covariates are clipped at +-10 on the horizon
(`max_covariate_z`, None to switch off). The package pools that
regression over all series of a call; here each window has its own. At horizon 1 there are no future
covariates, so TimesFM sees the temperature only.
"""

import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
import timesfm
from timesfm.torch import util

REPO = "google/timesfm-2.5-200m-pytorch"
REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"

# Channels of `lookback`: diffuse solar, direct solar, outdoor temperature, indoor temperature, u
TARGET = 3
COVARIATES = [0, 1, 2, 4]  # same order as the `covariates` argument of predict

XREG_TOL = 1e-6  # package: a standard deviation below this counts as constant
# Cut-off of jnp.linalg.pinv for the package's float32 8 x 8 (zero-padded) normal matrix; only used at ridge 0
PINV_RTOL = 10 * 8 * torch.finfo(torch.float32).eps


def precision_dtype(precision: str) -> torch.dtype | None:
    return {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def standardise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = x.mean(-1, keepdim=True)
    std = x.std(-1, keepdim=True, correction=0)
    varies = std > XREG_TOL
    std = torch.where(varies, std, 1.0)
    # Exactly zero for a constant series: rounding noise would otherwise get a coefficient at ridge 0
    return (x - mean) / std * varies, mean, std


def fit_xreg(
    target: torch.Tensor, past: torch.Tensor, future: torch.Tensor, ridge: float, max_z: float | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Regress each window's standardised target on its own standardised covariates.

    target (n, L), past (n, c, L), future (n, c, H), all float64. Returns the fit on the context
    (n, L) and on the horizon (n, H). Target and covariates have zero mean over the context, so the
    package's intercept is exactly zero and is left out.

    A covariate that barely moves in the lookback and then changes gets an enormous standardised value
    on the horizon, and the regression extrapolates by up to thousands of K; ridge does not prevent
    this. `max_z` clips those values; None gives exactly the package's regression.
    """
    x, mean, std = standardise(past)
    gram = x @ x.mT
    moment = x @ target[..., None]
    if ridge > 0:
        gram = gram + ridge * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
        beta = torch.cholesky_solve(moment, torch.linalg.cholesky(gram))
    else:
        beta = torch.linalg.pinv(gram, rtol=PINV_RTOL, hermitian=True) @ moment
    z = (future - mean) / std
    if max_z is not None:
        z = z.clamp(-max_z, max_z)
    return (beta.mT @ x)[:, 0], (beta.mT @ z)[:, 0]


class TimesFMForecaster:
    """Batched TimesFM-2.5 point (median) forecasts for complete contexts and horizons up to 128.

    Same result as the package's compiled `forecast` with normalize_inputs=True and
    force_flip_invariance=True. One forward pass is enough, so there is no decode cache, and the
    other quantiles and the quantile head, which do not change the median, are not computed.
    """

    def __init__(self, precision: str = "fp16", flip_invariance: bool = True, device: str | None = None):
        self.package = timesfm.TimesFM_2p5_200M_torch.from_pretrained(REPO, revision=REVISION, torch_compile=False)
        self.model = self.package.model
        self.device = torch.device(device) if device else self.model.device
        self.model.to(self.device).eval()
        self.flip_invariance = flip_invariance
        self.autocast_dtype = precision_dtype(precision)

    def _layers(self, hidden: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        for layer in self.model.stacked_xf:
            hidden, _ = layer(hidden, mask, None)
        return hidden

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
        model = self.model
        patches = x.reshape(len(x), -1, model.p)
        observed = torch.zeros_like(patches, dtype=torch.bool)
        stats = tuple(torch.zeros(len(x), device=x.device) for _ in range(3))
        means, stds = [], []
        for i in range(patches.shape[1]):
            stats, _ = util.update_running_stats(*stats, patches[:, i], observed[:, i])
            means.append(stats[1])
            stds.append(stats[2])
        normed = util.revin(patches, torch.stack(means, 1), torch.stack(stds, 1))
        if self.flip_invariance:  # the running statistics of -x are the same up to sign
            normed = torch.cat([normed, -normed])
        hidden = model.tokenizer(torch.cat([normed, torch.zeros_like(normed)], dim=-1))
        with torch.autocast(self.device.type, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None):
            hidden = self._layers(hidden)
        out = model.output_projection_point(hidden[:, -1].float())
        median = out.reshape(len(out), model.o, model.q)[..., model.aridx]
        if self.flip_invariance:
            upright, flipped = median.chunk(2)
            median = (upright - flipped) / 2
        return util.revin(median, means[-1], stds[-1], reverse=True)

    @torch.inference_mode()
    def forecast(self, series: torch.Tensor, horizon: int) -> torch.Tensor:
        """Median forecast of (n, L) series, L a multiple of 32: (n, horizon) in the dtype of `series`."""
        if horizon > self.model.o or series.shape[1] % self.model.p:
            raise ValueError(f"unsupported horizon {horizon} or context length {series.shape[1]}")
        mean = series.mean(-1, keepdim=True)
        std = series.std(-1, keepdim=True)
        x = util.revin(series, mean, std).to(torch.float32)
        return util.revin(self._decode(x)[:, :horizon].to(series.dtype), mean, std, reverse=True)

    @torch.inference_mode()
    def forecast_with_covariates(
        self, target: torch.Tensor, past: torch.Tensor, future: torch.Tensor, ridge: float, max_z: float | None = None
    ) -> torch.Tensor:
        """`xreg + timesfm`, one regression per window. target (n, L), past (n, c, L), future (n, c, H)."""
        y, mean, std = standardise(target)
        fit_context, fit_horizon = fit_xreg(y, past, future, ridge, max_z)
        return (self.forecast(y - fit_context, future.shape[-1]) + fit_horizon) * std + mean


class TimesFMModel:
    """Model class for ctf4science.windowed_runner (contract: FitGroup in, Kelvin out)."""

    setting_independent = True  # zero-shot and few-shot inputs are identical

    def __init__(self, config: dict, group):
        model = config["model"]
        self.horizon = group.horizon
        self.batch_size = int(model.get("batch_size", 4096))
        self.ridge = float(model["ridge"])
        self.max_z = model.get("max_covariate_z", 10.0)  # None: the package's behaviour
        self.use_covariates = bool(model.get("use_covariates", True)) and self.horizon > 1
        if model.get("point_forecast", "median") != "median":
            raise ValueError("TimesFM-2.5 is evaluated with the median forecast only")
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
        self.forecaster = TimesFMForecaster(
            model.get("precision", "fp16"),
            flip_invariance=bool(model.get("flip_invariance", True)),
        )

    def fit(self, train_data) -> None:
        """Pretrained model: nothing is fitted (the regression belongs to each window)."""

    def predict(self, lookback: np.ndarray, covariates: np.ndarray | None, buildings: np.ndarray) -> np.ndarray:
        w, _, b, _ = lookback.shape
        out = np.empty((w * b, self.horizon), dtype=np.float32)
        if self.use_covariates and covariates is None:
            raise ValueError("horizon 96 needs the future covariates")
        device = self.forecaster.device
        # Window i*b + j is window i of building j. float64: temperatures in K have small variations
        for start in range(0, w * b, self.batch_size):
            i, j = np.divmod(np.arange(start, min(start + self.batch_size, w * b)), b)
            past = torch.from_numpy(np.ascontiguousarray(lookback[i, :, j])).to(device).double()  # (n, L, 5)
            target = past[..., TARGET]
            if self.use_covariates:
                future = torch.from_numpy(np.ascontiguousarray(covariates[i, :, j])).to(device).double()
                forecast = self.forecaster.forecast_with_covariates(
                    target, past[..., COVARIATES].mT, future.mT, self.ridge, self.max_z
                )
            else:
                forecast = self.forecaster.forecast(target, self.horizon)
            out[start : start + len(i)] = forecast.cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("TimesFM-2.5 returned a non-finite forecast")
        return out.reshape(w, b, self.horizon).transpose(0, 2, 1)
