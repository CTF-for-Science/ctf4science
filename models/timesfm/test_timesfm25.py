"""TimesFM-2.5 tests. They need the cached weights and are meant for a GPU job: pytest test_timesfm25.py"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from types import SimpleNamespace

import numpy as np
import pytest
import timesfm
import torch
from timesfm25 import COVARIATES, TARGET, TimesFMForecaster, TimesFMModel, fit_xreg, standardise


def make_windows(w=5, b=3, horizon=96, seed=0):
    """Building-like windows in the contract's layout, with awkward cases in some of them."""
    rng = np.random.default_rng(seed)
    steps = 96 + horizon
    time = np.arange(steps)[:, None, None] + rng.integers(0, 96, (1, w, b))
    sun = np.clip(np.sin(2 * np.pi * time / 96), 0, None)
    x = np.empty((steps, w, b, 5))
    x[..., 0] = 200 * sun * rng.uniform(0.2, 1, (1, w, b))
    x[..., 1] = 700 * sun * rng.uniform(0, 1, (1, w, b))
    x[..., 2] = 275 + 5 * sun + rng.normal(0, 0.2, x.shape[:3])
    x[..., 4] = np.repeat(rng.uniform(0, 1, (steps // 12 + 1, w, b)), 12, axis=0)[:steps]
    x[..., 4][:, 0] = 0.0  # heating off all day
    x[..., 1][:96, 1] = 0.0  # no direct sun in the lookback, sun over the horizon
    x[..., 0][:, 2] = 0.3 * x[..., 1][:, 2]  # collinear solar channels
    x[..., 3] = 293 + np.cumsum(0.05 * (x[..., 4] - 0.4) + 1e-4 * x[..., 0] + rng.normal(0, 0.01, x.shape[:3]), axis=0)
    x = np.moveaxis(x, 0, 1).astype(np.float32)  # (w, steps, b, 5)
    lookback, covariates = x[:, :96], x[:, 96:][..., [0, 1, 2, 4]]
    lookback.setflags(write=False)
    covariates.setflags(write=False)
    return lookback, covariates


@pytest.fixture(scope="module")
def forecaster():
    forecaster = TimesFMForecaster("fp32")
    # The model card's settings, plus return_backcast, which the covariate regression requires
    forecaster.package.compile(
        timesfm.ForecastConfig(
            max_context=96,
            max_horizon=128,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
            return_backcast=True,
        )
    )
    return forecaster


def flatten(x):
    x = torch.from_numpy(np.array(x)).double()
    return x.transpose(1, 2).flatten(0, 1).transpose(1, 2)  # (w*b, channels, time)


def test_forecast_matches_package(forecaster):
    target = flatten(make_windows()[0])[:, TARGET]
    ours = forecaster.forecast(target.to(forecaster.device), 96).cpu().numpy()
    package = np.concatenate([forecaster.package.forecast(96, [t])[0][:, -96:] for t in target.numpy()])
    np.testing.assert_allclose(ours, package, atol=2e-3)


@pytest.mark.parametrize("ridge", [0.0, 1.0, 10.0])
def test_covariates_match_package_one_window_at_a_time(forecaster, ridge):
    lookback, covariates = make_windows()
    past, future = flatten(lookback), flatten(covariates)
    device = forecaster.device
    ours = forecaster.forecast_with_covariates(
        past[:, TARGET].to(device), past[:, COVARIATES].to(device), future.to(device), ridge
    )
    package = []
    for p, f in zip(past.numpy(), future.numpy()):
        dynamic = {str(c): [np.concatenate([p[c], f[k]])] for k, c in enumerate(COVARIATES)}
        point, _ = forecaster.package.forecast_with_covariates(
            [p[TARGET]], dynamic_numerical_covariates=dynamic, xreg_mode="xreg + timesfm", ridge=ridge
        )
        package.append(point[0])
    np.testing.assert_allclose(ours.cpu().numpy(), np.stack(package), atol=5e-3)


def test_regression_is_finite_for_constant_inputs():
    """All covariates constant in the lookback: the regression is zero, whatever the horizon holds."""
    target = torch.linspace(290, 295, 96, dtype=torch.float64)[None]
    past = torch.full((1, 4, 96), 293.15, dtype=torch.float64)
    future = torch.linspace(0, 900, 96, dtype=torch.float64).expand(1, 4, 96)
    for ridge in (0.0, 10.0):
        context, horizon = fit_xreg(standardise(target)[0], past, future, ridge)
        assert context.abs().max() < 1e-9 and horizon.abs().max() < 1e-9


def test_max_z_limits_extrapolation():
    """u almost constant in the lookback, then switched on: unbounded by default, bounded with max_z."""
    target = torch.linspace(290, 295, 96, dtype=torch.float64)[None]
    past = torch.zeros((1, 4, 96), dtype=torch.float64)
    past[0, 3, 48:] = 1e-4
    future = torch.ones((1, 4, 96), dtype=torch.float64)
    y = standardise(target)[0]
    assert fit_xreg(y, past, future, 10.0)[1].abs().max() > 1000
    assert fit_xreg(y, past, future, 10.0, max_z=10.0)[1].abs().max() < 10.01


@pytest.mark.parametrize("horizon", [1, 96])
def test_contract(horizon):
    """Shape, dtype, Kelvin range, and no dependence on how windows and buildings are chunked."""
    model = TimesFMModel({"model": {"batch_size": 7, "ridge": 10.0}}, SimpleNamespace(horizon=horizon))
    model.fit([])
    lookback, covariates = make_windows(horizon=horizon)
    covariates = covariates if horizon > 1 else None
    full = model.predict(lookback, covariates, np.arange(3))
    assert full.shape == (5, horizon, 3) and full.dtype == np.float32
    assert np.abs(full - lookback[:, -1:, :, TARGET]).max() < 15
    part = model.predict(lookback[1:4, :, 1:], None if covariates is None else covariates[1:4, :, 1:], np.arange(1, 3))
    np.testing.assert_allclose(part, full[1:4, :, 1:], atol=0.02)  # fp16 kernels vary slightly with batch shape
