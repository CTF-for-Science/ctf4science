# 3R2C grey-box model

A lumped resistance-capacitance model with three resistances and two capacitances for `buildings`. Zero-shot fits
one system to pooled forecasts from up to 12 evenly spaced source series. Few-shot fits each target's
October–December data.

```
Ci dTi/dt = (Tw - Ti)/Riw + (To - Ti)/Rio + Qh u + Ad I_dif + Ab I_dir + Q0     indoor air
Cw dTw/dt = (Ti - Tw)/Riw + (To - Tw)/Rwo                                       wall (hidden)
```

- **Units:** heating power is not available, only `u`. Scaling every C, 1/R and gain by one factor leaves the
  temperatures unchanged, so R and C can only be identified relative to the full heating power `Qh`, which is set to 1.
  R is then the temperature rise in K per full heating power. Time constants and ratios need no such convention.
- **Fit:** independently fit each task with bounded least squares on errors at its forecast horizon. The first
  search fits 8 parameter starts with up to 96 evenly spaced forecast origins per series. Refine the best start
  using up to 384 evenly spaced origins per series. Both horizons use the same rule.
- **Wall temperature:** estimated for every window from its lookback with a Kalman filter. Its noise ratio is the
  ninth fitted parameter.
- **Input timing:** over a step `[t, t+1]`, `u[t]` acts (seen in the step responses of the random-walk data) with the
  mean of the weather at `t` and `t+1`. At horizon 1 the next weather row is unknown and the last one is held.

`fit` writes `parameters_3r2c.csv` (R, C, gains, time constants, fit error and parameters at a bound, one row per
fit) and `parameters_3r2c.npz` to the task's checkpoint folder. Few-shot runs store one checkpoint per shard.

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

The six zero-shot and few-shot config bundles cover all 12 independently fitted tasks.
The options of `run.py` are described in `ctf4science/windowed_runner.py`.
