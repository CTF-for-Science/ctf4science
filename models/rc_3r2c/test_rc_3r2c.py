"""Tests of the 3R2C core on synthetic data. Run inside a Slurm job: .venv/bin/python -m pytest test_rc_3r2c.py"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

import rc_3r2c
from rc_3r2c import DT, PARAMS, RC3R2C, physical_parameters

N_T = 4000
TRUE = np.array([
    [1.5, 0.03, 0.05, 0.005, 4.0, 2e-3, 1e-3, 0.1, 1e-3],
    [0.6, 0.02, 0.10, 0.010, 2.0, 1e-3, 3e-3, 0.05, 1e-3],
])


def matrices(theta):
    k_iw, k_wi, k_io, k_wo = theta[:4]
    a = np.array([[-(k_iw + k_io), k_iw], [k_wi, -(k_wi + k_wo)]])
    ad = expm(a * DT)
    return ad, np.linalg.solve(a, ad - np.eye(2)) @ np.array([[k_io, 1.0], [k_wo, 0.0]])


def simulate(noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n = len(TRUE)
    data = np.zeros((N_T, n, 5))
    hour = np.arange(N_T) * DT
    sun = np.clip(np.sin(2 * np.pi * (hour - 6) / 24), 0, None)[:, None]
    cloud = np.repeat(rng.uniform(0, 1, (N_T // 32, n)), 32, axis=0)
    data[:, :, 0], data[:, :, 1] = 150 * sun * cloud, 500 * sun * (1 - cloud)
    data[:, :, 2] = 278 + 4 * np.sin(2 * np.pi * (hour - 9) / 24)[:, None] + np.repeat(rng.normal(0, 3, (N_T // 100, n)), 100, axis=0)
    data[:, :, 4] = np.repeat(rng.uniform(0, 1, (N_T // 20, n)), 20, axis=0)
    wall = np.zeros((N_T, n))
    for i, theta in enumerate(TRUE):
        ad, bd = matrices(theta)
        state = np.array([293.0, 291.0])
        data[0, i, 3], wall[0, i] = state
        for t in range(N_T - 1):
            dif, dir_, out = 0.5 * (data[t, i, :3] + data[t + 1, i, :3])  # weather: mean over the step
            gain = theta[5] * dif + theta[6] * dir_ + theta[4] * data[t, i, 4] + theta[7]  # u: from its own row on
            state = ad @ state + bd @ np.array([out, gain])
            data[t + 1, i, 3], wall[t + 1, i] = state
    data[..., 3] += noise * rng.standard_normal((N_T, n))
    return data, wall


def model(tmp_path, horizon=96, *, few_shot=True, **settings):
    group = SimpleNamespace(horizon=horizon, few_shot=few_shot, checkpoint_dir=tmp_path)
    return RC3R2C({"model": {"seed": 0, "n_starts": 6, **settings}}, group)


def windows(data, starts, horizon):
    look = np.stack([data[s : s + 96] for s in starts])
    cov = np.stack([data[s + 96 : s + 96 + horizon][..., [0, 1, 2, 4]] for s in starts])
    return look, cov, np.stack([data[s + 96 : s + 96 + horizon, :, 3] for s in starts])


def test_recovers_known_system(tmp_path):
    data, _ = simulate()
    m = model(tmp_path)
    m.fit([np.full((10, 7, 5), np.nan), data])  # sources must be ignored
    np.testing.assert_allclose(m.theta[:, :7], TRUE[:, :7], rtol=0.05)
    look, cov, truth = windows(data, [500, 1777, 3000], 96)
    assert np.abs(m.predict(look, cov, np.arange(2)) - truth).max() < 0.05
    assert (tmp_path / "parameters_3r2c.csv").read_text().count("\n") == 3


def test_wall_is_estimated_from_the_lookback():
    """With the true parameters, forecasts are exact although the wall is never given."""
    data, _ = simulate()
    look, cov, truth = windows(data, [500, 1777, 3000], 96)
    pred = rc_3r2c._forecast(look, cov, TRUE, 96)
    assert np.abs(pred - truth).max() < 0.02


def test_horizon_1_holds_last_inputs(tmp_path):
    data, _ = simulate()
    look, _, _ = windows(data, [500, 1777], 1)
    m = model(tmp_path, horizon=1)
    m.theta = TRUE
    held = look[:, -1:][..., [0, 1, 2, 4]]
    np.testing.assert_array_equal(m.predict(look, None, np.arange(2)), rc_3r2c._forecast(look, held, TRUE, 1))


def test_batching(tmp_path):
    data = simulate(noise=0.05)[0].astype(np.float32)
    look, cov, _ = windows(data, [500, 1777, 3000], 96)
    m = model(tmp_path)
    m.theta = TRUE
    full = m.predict(look, cov, np.arange(2))
    np.testing.assert_array_equal(m.predict(look[1:2, :, [1]], cov[1:2, :, [1]], np.array([1])), full[1:2, :, [1]])


def test_fit_and_forecast_use_the_same_equations():
    data = simulate(noise=0.05)[0]
    starts = np.array([500, 1777])
    look, cov, truth = windows(data, starts, 96)
    pred = rc_3r2c._forecast(look, cov, TRUE, 96)
    x = data[:, 1, [0, 1, 2, 4]].copy()
    x[:, 2] -= 293.15
    errors = rc_3r2c._fit_residuals(np.log(TRUE[1]), data[:, 1, 3] - 293.15, x, starts, 96)
    np.testing.assert_allclose(errors.reshape(2, 96), (pred - truth)[:, :, 1], atol=1e-4)


def test_physical_parameters_are_consistent():
    p = physical_parameters(TRUE)
    np.testing.assert_allclose(1 / (p["R_iw [K/Qh]"] * p["C_w [h Qh/K]"]), TRUE[:, 1])
    np.testing.assert_allclose(1 / (p["R_wo [K/Qh]"] * p["C_w [h Qh/K]"]), TRUE[:, 3])
    k_iw, k_wi, k_io, k_wo = TRUE[0, :4]
    rates = -np.linalg.eigvals([[-(k_iw + k_io), k_iw], [k_wi, -(k_wi + k_wo)]])
    np.testing.assert_allclose([p["tau_fast [h]"][0], p["tau_slow [h]"][0]], 1 / np.sort(rates)[::-1])


def test_saved_fit_is_reused_only_for_the_same_data(tmp_path):
    data, _ = simulate()
    settings = dict(n_starts=1, coarse_windows=8, fine_windows=8)
    first = model(tmp_path, **settings)
    first.fit([data])
    saved = (tmp_path / "parameters_3r2c.npz").stat().st_mtime_ns
    model(tmp_path, **settings).fit([data])
    assert (tmp_path / "parameters_3r2c.npz").stat().st_mtime_ns == saved
    model(tmp_path, **settings).fit([data[:3500]])
    assert (tmp_path / "parameters_3r2c.npz").stat().st_mtime_ns != saved


@pytest.mark.parametrize("horizon", [1, 96])
def test_zero_shot_fits_one_source_pool_and_projects_all_targets(tmp_path, monkeypatch, horizon):
    data, _ = simulate()
    fit_inputs = []

    def fit_stub(ti, x, **settings):
        fit_inputs.append((ti.copy(), x.copy(), settings))
        return TRUE[0], 0.0, np.array([0.0])

    monkeypatch.setattr(rc_3r2c, "fit_system", fit_stub)
    m = model(tmp_path, horizon, few_shot=False)
    m.fit([data])
    assert len(fit_inputs) == 1
    ti, x, settings = fit_inputs[0]
    np.testing.assert_array_equal(ti, data[:, :, 3].T)
    np.testing.assert_array_equal(x, data[..., [0, 1, 2, 4]].transpose(1, 0, 2))
    assert settings["coarse_windows"] == rc_3r2c.COARSE_WINDOWS
    assert settings["fine_windows"] == rc_3r2c.FINE_WINDOWS
    look, cov, _ = windows(data, [500, 1777], horizon)
    future = cov if horizon == 96 else None
    inputs = cov if future is not None else cov[:, :0]
    expected = rc_3r2c._forecast(look, inputs, np.repeat(TRUE[:1], 2, axis=0), horizon)
    np.testing.assert_array_equal(m.predict(look, future, [27, 300]), expected)


def test_pooled_residuals_reset_wall_at_each_series():
    data, _ = simulate()
    ti = np.ascontiguousarray(data[..., 3].T - 293.15)
    x = np.ascontiguousarray(data[..., [0, 1, 2, 4]].transpose(1, 0, 2))
    x[..., 2] -= 293.15
    starts = np.array([120, 500])
    log_theta = np.log(TRUE[0])
    individual = [rc_3r2c._fit_residuals(log_theta, t, inputs, starts, 96) for t, inputs in zip(ti, x)]
    np.testing.assert_array_equal(rc_3r2c._pooled_residuals(log_theta, ti, x, starts, 96), np.concatenate(individual))


@pytest.mark.parametrize("corner", ["low", "high"])
def test_bounds_are_finite(corner):
    data, _ = simulate()
    look, cov, _ = windows(data, [500], 96)
    theta = np.tile([p[2] if corner == "low" else p[3] for p in PARAMS], (2, 1))
    assert np.isfinite(rc_3r2c._forecast(look, cov, theta, 96)).all()
