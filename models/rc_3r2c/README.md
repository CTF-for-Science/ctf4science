# 3R2C grey-box model

A lumped resistance-capacitance model with three resistances and two capacitances, fitted separately to each target
building of the `buildings` dataset (few-shot pairs only).

```
Ci dTi/dt = (Tw - Ti)/Riw + (To - Ti)/Rio + Qh u + Ad I_dif + Ab I_dir + Q0     indoor air
Cw dTw/dt = (Ti - Tw)/Riw + (To - Tw)/Rwo                                       wall (hidden)
```

- **Units:** heating power is not available, only `u`. Scaling every C, 1/R and gain by one factor leaves the
  temperatures unchanged, so R and C can only be identified relative to the full heating power `Qh`, which is set to 1.
  R is then the temperature rise in K per full heating power. Time constants and ratios need no such convention.
- **Fit:** bounded least squares on forecast errors of the group's own horizon, from 8 starts. Two thermal masses
  cannot match both the first step and a whole day, so the parameters differ between horizons. Use the horizon-96
  ones for interpretation. Nothing is tuned.
- **Wall temperature:** estimated for every window from its lookback with a Kalman filter. Its noise ratio is the
  ninth fitted parameter.
- **Input timing:** over a step `[t, t+1]`, `u[t]` acts (seen in the step responses of the random-walk data) with the
  mean of the weather at `t` and `t+1`. At horizon 1 the next weather row is unknown and the last one is held.

`fit` writes `parameters_3r2c.csv` (R, C, gains, time constants, fit error and parameters at a bound, one row per
building) and `parameters_3r2c.npz` to the fit group's checkpoint folder. In a sharded run, every shard has its own.

Under PI control many buildings hit a parameter bound (see the `at bound` column): `u` follows the indoor temperature, so
the parameters are not all identifiable. When `g_h` is at its bound, R and C in units of `Qh` are meaningless.

## Usage

```bash
sbatch setup_env.sh                                # environment in ./.venv
# the following run inside a Slurm job, from this folder
.venv/bin/python -m pytest test_rc_3r2c.py
.venv/bin/python run.py config/config_buildings_fs_PI_h96.yaml --split validation --subset
.venv/bin/python run_profile.py config/config_buildings_fs_PI_h96.yaml
.venv/bin/python optimize_parameters.py --config-path tuning_config/config_buildings_fs_PI_h96.yaml
```

Configs exist for the four few-shot fit groups: `fs_PI_h1`, `fs_RW_h1`, `fs_PI_h96` (exact and noisy
weather) and `fs_RW_h96`. The options of `run.py` are described in `ctf4science/windowed_runner.py`.
