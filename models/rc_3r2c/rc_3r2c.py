"""3R2C grey-box model for the buildings dataset (windowed forecasting).

Two temperatures per building, indoor air Ti and a hidden wall Tw:

    Ci dTi/dt = (Tw - Ti)/Riw + (To - Ti)/Rio + Qh u + Ad I_dif + Ab I_dir + Q0
    Cw dTw/dt = (Ti - Tw)/Riw + (To - Tw)/Rwo

Heating power is not available, only u in [0, 1]. Scaling every C, 1/R and gain by one
factor leaves the temperatures unchanged, so only ratios can be identified. The fit uses the
rates in ``PARAMS``; `physical_parameters` reports R and C in units of the full heating
power Qh = 1 (R is then the temperature rise in K per full heating power).

Fit bounded nonlinear least squares to the errors of forecasts of the task's
horizon. Fit one model to pooled source forecasts in zero-shot and one model
per target in few-shot. Both use evenly spaced origins and the same solver.

Wall temperature: a Kalman filter over the window's own lookback. Ti is taken as measured, so
the filter has one state; its noise ratio is fitted with the other parameters.

Inputs over a step [t, t+1]: u[t], because step changes of u in the random-walk data act from
their own row on and u[t+1] has no effect; and the mean of the weather at t and t+1, which are
samples of a continuous signal. At horizon 1 the weather at t+1 is unknown and the last row of
the lookback is held; u is known.
"""

import csv
import hashlib
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "1"))

import numpy as np
from numba import njit, prange
from scipy.optimize import least_squares

INPUTS = [0, 1, 2, 4]  # data channels, in the order of the covariates
TARGET = 3
DT = 0.25  # h
LOOKBACK = 96
P0 = 1e4  # initial wall variance over the variance of the one-step air error
SOURCE_SERIES = 12
COARSE_WINDOWS = 96
FINE_WINDOWS = 384

# name, unit, lower bound, upper bound, low and high end of the random starts. All fitted in log space.
PARAMS = [
    ("k_iw", "1/h", 1e-3, 1e2, 2e-1, 2e1),  # 1/(Riw Ci)
    ("k_wi", "1/h", 1e-5, 2e0, 2e-3, 2e-1),  # 1/(Riw Cw)
    ("k_io", "1/h", 1e-5, 2e0, 5e-3, 2e-1),  # 1/(Rio Ci)
    ("k_wo", "1/h", 1e-6, 5e-1, 5e-4, 5e-2),  # 1/(Rwo Cw)
    ("g_h", "K/h", 1e-3, 1e3, 1e0, 1e2),  # Qh/Ci
    ("g_dif", "K/h per W/m2", 1e-7, 1e1, 1e-4, 1e-1),  # Ad/Ci
    ("g_dir", "K/h per W/m2", 1e-7, 1e1, 1e-4, 1e-1),  # Ab/Ci
    ("g_0", "K/h", 1e-5, 1e2, 1e-2, 1e0),  # Q0/Ci
    ("noise", "-", 1e-6, 1e2, 1e-3, 1e0),  # wall over air process noise (variance ratio)
]
LOWER = np.log([p[2] for p in PARAMS])
UPPER = np.log([p[3] for p in PARAMS])


@njit(cache=True, nogil=True)
def _discretise(theta):
    """Exact one-step matrices (zero-order hold) and Kalman gains of the wall filter."""
    k_iw, k_wi, k_io, k_wo = theta[0], theta[1], theta[2], theta[3]
    a, b, c, d = -(k_iw + k_io), k_iw, k_wi, -(k_wi + k_wo)
    mid, half = 0.5 * (a + d), 0.5 * (a - d)
    root = math.sqrt(half * half + b * c)  # real, because b c > 0
    # e^(mid t) cosh and sinh, written to avoid overflow
    up, down = math.exp((mid + root) * DT), math.exp((mid - root) * DT)
    ch, sh = 0.5 * (up + down), 0.5 * (up - down) / root
    a11, a12, a21, a22 = ch + sh * half, sh * b, sh * c, ch - sh * half
    # B = A^-1 (Ad - I)
    det = a * d - b * c
    b11 = (d * (a11 - 1.0) - b * a21) / det
    b12 = (d * a12 - b * (a22 - 1.0)) / det
    b21 = (-c * (a11 - 1.0) + a * a21) / det
    b22 = (-c * a12 + a * (a22 - 1.0)) / det
    gains = np.empty(LOOKBACK - 1)
    var = P0
    for t in range(LOOKBACK - 1):
        s = a12 * a12 * var + 1.0
        gains[t] = a22 * a12 * var / s
        var = a22 * a22 * var + theta[8] - gains[t] * gains[t] * s
    coef = np.array([
        a11, a12, a21, a22,
        b11 * k_io + b12 * k_wo, b21 * k_io + b22 * k_wo,  # outdoor temperature on air, wall
        b11, b21,  # air gain [K/h] on air, wall
    ])
    return coef, gains


@njit(cache=True, nogil=True)
def _fit_residuals(log_theta, ti, x, starts, horizon):
    """Errors of forecasts from every start; ti (time,), x (time, 4). Returns a flat array."""
    theta = np.exp(log_theta)
    c, gains = _discretise(theta)
    n_t = len(ti)
    on_air, on_wall = np.empty(n_t), np.empty(n_t)  # effect of the inputs over [t-1, t]
    for t in range(1, n_t):
        dif, dir_, to = 0.5 * (x[t - 1, 0] + x[t, 0]), 0.5 * (x[t - 1, 1] + x[t, 1]), 0.5 * (x[t - 1, 2] + x[t, 2])
        g = theta[5] * dif + theta[6] * dir_ + theta[4] * x[t - 1, 3] + theta[7]
        on_air[t] = c[4] * to + c[6] * g
        on_wall[t] = c[5] * to + c[7] * g
    out = np.empty(len(starts) * horizon)
    m = 0
    for s in starts:
        tw = ti[s]
        for t in range(LOOKBACK - 1):
            air = ti[s + t]
            error = ti[s + t + 1] - (c[0] * air + c[1] * tw + on_air[s + t + 1])
            tw = c[2] * air + c[3] * tw + on_wall[s + t + 1] + gains[t] * error
        air = ti[s + LOOKBACK - 1]
        if horizon == 1:  # the next weather is unknown when forecasting: hold the last one
            t = s + LOOKBACK
            old = x[t - 1]
            g = theta[5] * old[0] + theta[6] * old[1] + theta[4] * old[3] + theta[7]
            out[m] = c[0] * air + c[1] * tw + c[4] * old[2] + c[6] * g - ti[t]
            m += 1
            continue
        for t in range(s + LOOKBACK, s + LOOKBACK + horizon):
            air, tw = c[0] * air + c[1] * tw + on_air[t], c[2] * air + c[3] * tw + on_wall[t]
            out[m] = air - ti[t]
            m += 1
    return out


@njit(parallel=True, cache=True)
def _forecast(lookback, covariates, theta, horizon):
    """lookback (w, 96, n, 5), covariates (w, h, n, 4) or (w, 0, n, 4) to hold the last inputs; theta (n, 9)."""
    n_w, n_look, n, _ = lookback.shape
    known = covariates.shape[1] > 0
    c, gains = np.empty((8, n)), np.empty((LOOKBACK - 1, n))
    for i in range(n):
        c_i, gains_i = _discretise(theta[i])
        c[:, i] = c_i
        gains[:, i] = gains_i
    g_h, g_dif, g_dir, g_0 = theta[:, 4].copy(), theta[:, 5].copy(), theta[:, 6].copy(), theta[:, 7].copy()
    out = np.empty((n_w, horizon, n), dtype=np.float32)
    for w in prange(n_w):
        air, tw = np.empty(n), np.empty(n)
        for i in range(n):
            air[i] = lookback[w, 0, i, 3] - 293.15
            tw[i] = air[i]
        for t in range(1, n_look):
            old, now = lookback[w, t - 1], lookback[w, t]
            for i in range(n):
                gain = 0.5 * (g_dif[i] * (old[i, 0] + now[i, 0]) + g_dir[i] * (old[i, 1] + now[i, 1])) + g_h[i] * old[i, 4] + g_0[i]
                to = 0.5 * (old[i, 2] + now[i, 2]) - 293.15
                measured = now[i, 3] - 293.15
                error = measured - (c[0, i] * air[i] + c[1, i] * tw[i] + c[4, i] * to + c[6, i] * gain)
                tw[i] = c[2, i] * air[i] + c[3, i] * tw[i] + c[5, i] * to + c[7, i] * gain + gains[t - 1, i] * error
                air[i] = measured
        last = lookback[w, n_look - 1]
        x_old, x_new = np.empty((4, n)), np.empty((4, n))
        for i in range(n):
            x_old[0, i], x_old[1, i], x_old[2, i], x_old[3, i] = last[i, 0], last[i, 1], last[i, 2], last[i, 4]
        x_new[:] = x_old
        for h in range(horizon):
            if known:
                for i in range(n):
                    for k in range(4):
                        x_new[k, i] = covariates[w, h, i, k]
            for i in range(n):
                to = 0.5 * (x_old[2, i] + x_new[2, i]) - 293.15
                gain = 0.5 * (g_dif[i] * (x_old[0, i] + x_new[0, i]) + g_dir[i] * (x_old[1, i] + x_new[1, i])) + g_h[i] * x_old[3, i] + g_0[i]
                new = c[0, i] * air[i] + c[1, i] * tw[i] + c[4, i] * to + c[6, i] * gain
                tw[i] = c[2, i] * air[i] + c[3, i] * tw[i] + c[5, i] * to + c[7, i] * gain
                air[i] = new
                out[w, h, i] = new + 293.15
            x_old[:] = x_new
    return out


@njit(cache=True, nogil=True)
def _pooled_residuals(log_theta, ti, x, starts, horizon):
    """Pool forecast errors, resetting the wall filter for each window of each series."""
    block = len(starts) * horizon
    residuals = np.empty(ti.shape[0] * block)
    for i in range(ti.shape[0]):
        residuals[i * block : (i + 1) * block] = _fit_residuals(log_theta, ti[i], x[i], starts, horizon)
    return residuals


def _evenly_spaced(size, limit):
    return np.linspace(0, size - 1, min(size, limit), dtype=np.int64)


def fit_system(ti, x, horizon, n_starts, seed, coarse_windows, fine_windows):
    """Fit one parameter set to intact series of indoor temperature (series, time) and covariates."""
    ti = np.ascontiguousarray(ti - 293.15)
    x = np.ascontiguousarray(x).copy()
    x[..., 2] -= 293.15
    origins = ti.shape[1] - LOOKBACK - horizon + 1
    if origins < 1:
        raise ValueError("3R2C needs a complete training lookback and forecast horizon")
    coarse = _evenly_spaced(origins, coarse_windows)
    fine = _evenly_spaced(origins, fine_windows)
    low, high = np.log([p[4] for p in PARAMS]), np.log([p[5] for p in PARAMS])
    # the same starts for every building: the first is the centre of the range
    points = np.random.default_rng(seed).uniform(low, high, size=(n_starts, len(PARAMS)))
    points[0] = 0.5 * (low + high)
    options = dict(bounds=(LOWER, UPPER), method="trf", x_scale=1.0)
    runs = [least_squares(_pooled_residuals, p, args=(ti, x, coarse, horizon), max_nfev=60, **options) for p in points]
    best = min(runs, key=lambda r: r.cost)
    final = least_squares(_pooled_residuals, best.x, args=(ti, x, fine, horizon), max_nfev=60, **options)
    return np.exp(final.x), np.sqrt(np.mean(final.fun**2)), np.array([np.sqrt(np.mean(r.fun**2)) for r in runs])


def physical_parameters(theta):
    """R, C and time constants per building, in units of full heating power (Qh = 1). theta (n, 9)."""
    k_iw, k_wi, k_io, k_wo, g_h, g_dif, g_dir, g_0, noise = theta.T
    c_i = 1.0 / g_h
    c_w = c_i * k_iw / k_wi
    half = 0.5 * (k_wi + k_wo - k_iw - k_io)
    root = np.sqrt(half**2 + k_iw * k_wi)
    mid = 0.5 * (k_iw + k_io + k_wi + k_wo)
    slow = (k_iw * k_wo + k_io * k_wi + k_io * k_wo) / (mid + root)  # product of rates / fast rate
    return {
        "C_i [h Qh/K]": c_i,
        "C_w [h Qh/K]": c_w,
        "R_iw [K/Qh]": 1.0 / (k_iw * c_i),
        "R_io [K/Qh]": 1.0 / (k_io * c_i),
        "R_wo [K/Qh]": 1.0 / (k_wo * c_w),
        "A_dif [Qh per W/m2]": g_dif * c_i,
        "A_dir [Qh per W/m2]": g_dir * c_i,
        "Q_0 [Qh]": g_0 * c_i,
        "tau_fast [h]": 1.0 / (mid + root),
        "tau_slow [h]": 1.0 / slow,
    }


class RC3R2C:
    setting_independent = False
    fit_each_pair = True

    def __init__(self, config, group):
        model = config["model"]
        self.settings = dict(
            horizon=int(group.horizon),
            n_starts=int(model.get("n_starts", 8)),
            seed=int(model.get("seed", 0)),
            coarse_windows=int(model.get("coarse_windows", COARSE_WINDOWS)),
            fine_windows=int(model.get("fine_windows", FINE_WINDOWS)),
        )
        self.source_series = int(model.get("source_series", SOURCE_SERIES))
        if min(self.source_series, *(self.settings[k] for k in ("n_starts", "coarse_windows", "fine_windows"))) < 1:
            raise ValueError("3R2C needs positive counts for source series, starts and training windows")
        self.few_shot = group.few_shot
        self.horizon = int(group.horizon)
        self.directory = Path(group.checkpoint_dir)

    def fit(self, train_data):
        data = np.asarray(train_data[1] if self.few_shot and len(train_data) == 2 else train_data[0])
        if data.shape[1] == 0:
            raise ValueError("3R2C needs at least one building series")
        if not self.few_shot:
            data = data[:, _evenly_spaced(data.shape[1], self.source_series)]
        data = np.asarray(data, dtype=np.float64)
        checksum = hashlib.sha256(np.ascontiguousarray(data).view(np.uint8))
        checksum.update(repr((data.shape, self.few_shot, self.settings, PARAMS, P0)).encode())
        key = checksum.hexdigest()
        path = self.directory / "parameters_3r2c.npz"
        if path.exists():
            with np.load(path) as saved:
                if str(saved["key"]) == key:
                    self.theta, self.rmse, self.start_rmse = saved["theta"], saved["rmse"], saved["start_rmse"]
                    return
        series = data.transpose(1, 0, 2)
        ti, x = series[..., TARGET], series[..., INPUTS]
        if self.few_shot:
            jobs = [(ti[i : i + 1], x[i : i + 1]) for i in range(len(series))]
            with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))) as pool:
                fits = list(pool.map(lambda job: fit_system(*job, **self.settings), jobs))
        else:
            fits = [fit_system(ti, x, **self.settings)]
        self.theta, self.rmse, self.start_rmse = (np.array(v) for v in zip(*fits))
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.stem}.{os.getpid()}.npz")
        np.savez(temporary, key=key, theta=self.theta, rmse=self.rmse, start_rmse=self.start_rmse)
        os.replace(temporary, path)
        self._write_table(self.directory / "parameters_3r2c.csv")

    def _write_table(self, path):
        """One row per fit: physical parameters, fitted rates and which bounds were hit."""
        columns = physical_parameters(self.theta)
        columns.update({f"{p[0]} [{p[1]}]": self.theta[:, k] for k, p in enumerate(PARAMS)})
        columns["fit RMSE [K]"] = self.rmse
        log_theta = np.log(self.theta)
        at_bound = (log_theta - LOWER < 1e-2) | (UPPER - log_theta < 1e-2)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["building", *columns, "at bound"])
            for i in range(len(self.theta)):
                hit = " ".join(p[0] for p, h in zip(PARAMS, at_bound[i]) if h)
                writer.writerow([i if self.few_shot else "pooled_sources", *(f"{v[i]:.6g}" for v in columns.values()), hit])

    def predict(self, lookback, covariates, buildings):
        index = np.asarray(buildings) if self.few_shot else np.zeros(len(buildings), dtype=np.intp)
        theta = self.theta[index]
        known = lookback[:, :0, :, :4] if self.horizon == 1 else covariates
        return _forecast(lookback, known, theta, self.horizon)
