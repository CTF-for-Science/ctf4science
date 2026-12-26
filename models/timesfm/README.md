# TimesFM-3 on CTF4Buildings

The benchmark uses one frozen PyTorch checkpoint and the native `TimesFM3Forecaster.predict_batch` API. The output is the median indoor-temperature forecast in Kelvin. The checkpoint's weights use the [TimesFM Non-Commercial License](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE).

Each building-window is an independent model input. Both horizons receive the last 96 indoor temperatures and their diffuse solar, direct solar, outdoor temperature, and control observations. The one-step task supplies these four channels as past-only covariates. Day-ahead tasks also supply the next 96 covariate rows using clean or noisy weather from the benchmark. The frozen forecasts serve as the reference in both data settings.

From `models/timesfm`, prepare the environment and weights, then run the tests and a validation slice in a GPU job with the same Hugging Face cache.

```bash
sbatch setup_env.sh
.venv/bin/python -m pytest test_timesfm3_buildings.py
.venv/bin/python run_profile.py config/config_buildings_zs_h96.yaml --windows 8 --buildings 2
.venv/bin/python run.py config/config_buildings_zs_h96.yaml --split validation --subset
```

The evaluation presets use stride 35, which selects the same windows as both TabPFN variants. The native batch size is 16 building-windows per device. The parity tests run with CUDA and cached pinned weights.

The run, tuning, and profile entry points all use [`timesfm3_buildings.py`](timesfm3_buildings.py). [Pinned checkpoint](https://huggingface.co/google/timesfm-3.0-pytorch/tree/297aa8f81ab7e152fa70c00de64e2da596d50572) · [Pinned package API](https://github.com/google-research/timesfm/blob/v3.0.2/src/timesfm3/torch/timesfm3_forecaster.py)
