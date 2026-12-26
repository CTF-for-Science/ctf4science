"""Frozen TimesFM-3 for indoor-temperature forecasts with observed and future inputs."""

import os

import numpy as np

REPO = "google/timesfm-3.0-pytorch"
REVISION = "297aa8f81ab7e152fa70c00de64e2da596d50572"
TARGET = 3
COVARIATES = [0, 1, 2, 4]  # diffuse solar, direct solar, outdoor temperature and u


def load_forecaster(batch_size: int):
    """Load the pinned weights from the Hugging Face cache populated by setup_env.sh."""
    import torch
    from timesfm3.torch import TimesFM3Forecaster

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    return TimesFM3Forecaster.from_pretrained(
        REPO, revision=REVISION, local_files_only=True, per_core_batch_size=batch_size,
    )


class TimesFMModel:
    """Use the same multivariate median forecast at every task horizon."""

    setting_independent = True  # the same frozen forecast supplies both data settings

    def __init__(self, config: dict, group):
        self.horizon = group.horizon
        batch_size = int(config["model"].get("batch_size", 16))
        if batch_size < 1:
            raise ValueError("TimesFM batch_size must be positive")
        self.forecaster = load_forecaster(batch_size)

    def fit(self, train_data) -> None:
        """The pretrained checkpoint is fixed."""

    def predict(self, lookback: np.ndarray, covariates: np.ndarray | None, buildings: np.ndarray) -> np.ndarray:
        windows, context, n_buildings, _ = lookback.shape
        if (covariates is None) != (self.horizon == 1):
            raise ValueError("Future covariates are required for day-ahead forecasts and withheld for one step")

        # Each building-window becomes one independent model input.
        count = windows * n_buildings
        shape = (windows, self.horizon, n_buildings)
        if not count:
            return np.empty(shape, dtype=np.float32)
        past = lookback.transpose(0, 2, 3, 1)
        target = past[:, :, TARGET].reshape(count, context)
        observed = past[:, :, COVARIATES].reshape(count, len(COVARIATES), context)

        past_only, past_future = observed, None
        if covariates is not None:
            if covariates.shape != (*shape, len(COVARIATES)):
                raise ValueError("Future covariates must have shape (windows, horizon, buildings, 4)")
            future = covariates.transpose(0, 2, 3, 1).reshape(count, len(COVARIATES), self.horizon)
            past_only, past_future = None, np.concatenate((observed, future), axis=-1)

        outputs = self.forecaster.predict_batch(
            contexts=list(target),
            horizon=self.horizon,
            past_only_covariates=None if past_only is None else list(past_only),
            past_future_covariates=None if past_future is None else list(past_future),
        )
        forecast = np.asarray([output.forecast for output in outputs], dtype=np.float32)
        if forecast.shape != (count, self.horizon):
            raise ValueError(f"TimesFM returned {forecast.shape}, expected {(count, self.horizon)}")
        if not np.isfinite(forecast).all():
            raise FloatingPointError("TimesFM returned a non-finite forecast")
        return forecast.reshape(windows, n_buildings, self.horizon).transpose(0, 2, 1)
