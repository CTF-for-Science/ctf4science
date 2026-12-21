# TimesFM-2.5 on CTF4Buildings

Pretrained [TimesFM-2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch), used without tuning or fine-tuning.

```bash
sbatch setup_env.sh                                  # .venv and the pinned weights
export HF_HOME=... HF_HUB_OFFLINE=1                  # then, in a GPU job:
.venv/bin/python -m pytest test_timesfm25.py
.venv/bin/python run_opt.py tuning_config/config_buildings_zs_h96.yaml
.venv/bin/python run.py config/config_buildings_zs_h96.yaml --split validation --subset
```

- The model has no covariate input. At horizon 96 we follow the package's `forecast_with_covariates`
  (`xreg + timesfm`): a linear regression of indoor temperature on diffuse solar, direct solar, outdoor temperature
  and `u` is fitted on the 96 lookback steps, TimesFM forecasts the remainder, and the regression on the future
  covariates is added back. The package pools the regression over all series of a call; `timesfm25.py` fits one per
  window, in batch. Tests compare it with the package called one window at a time.
- At horizon 1 there are no future covariates, so the model sees the temperature only.
- Forecast: the median, which minimises the expected absolute error.
- Settings of the model card: `normalize_inputs` and `force_flip_invariance` (two passes per forecast). The quantile
  options do not affect the median.
- `precision: fp16` applies to the attention layers only. Older GPUs (RTX 6000) do not support bf16 natively.
- Zero-shot and few-shot inputs are identical, so the runner copies the zero-shot scores to the few-shot pairs.

## Departure from the package: capped covariates

`max_covariate_z: 10` clips each standardised covariate on the horizon to 10 lookback standard deviations around its
lookback mean. The package does not do this. The cap is on by default because a covariate that is *almost* constant in
the lookback and then changes makes the package's regression extrapolate by hundreds to thousands of K in a few windows,
which dominates RMSE; no ridge value prevents that. Covariates that are exactly constant (`u` in about 40% of the
lookback windows) get coefficient 0 and are not affected.

**For the package's exact behaviour set `max_covariate_z: null`** (and `ridge: 0`, the package's default penalty).
`ridge: 10` shrinks coefficients by about 10%. Ridge and cap were chosen on the held-out source buildings of the tuning
subset.
