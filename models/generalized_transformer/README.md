# Generalized Transformer

A Transformer encoder ([Vaswani et al.](https://arxiv.org/abs/1706.03762)) trained like the generalized LSTM. Each time step
of the lookback and, for horizon 96, of the forecast period is one token with a sinusoidal position; a linear layer gives the
temperature change at each forecast token. For horizon 1 it reads the last lookback token.

Only the `buildings` dataset is supported. The training procedure is shared by the generalized LSTM, Transformer and TiDE
and lives in `ctf4science/windowed_training.py`; this folder only defines the network.

## Training

- **Zero-shot (`zs_h1`, `zs_h96`):** AdamW on windows drawn uniformly over all source buildings and start times, with
  linear warm-up, cosine decay and gradient clipping. 10% of the training buildings, in all their excitations, are kept for
  early stopping; the validation split is never used for it.
- **Few-shot (`fs_*`):** one copy of the zero-shot network per target building, all parameters adjusted on its Oct-Dec data. All
  copies are trained in the same steps on one GPU. The last 2 weeks of each building's training data decide when its copy
  stops; the unchanged zero-shot network is a candidate too. Known issue: single buildings change slightly with the sharding.
- **Scaling:** inputs are z-scored per channel with the training buildings' statistics. The output is the change from the last seen
  indoor temperature, divided by its root mean square, so an untrained network is the persistence forecast.
- **Without future `u`:** set `future_u: false` in the zero-shot config. Fine-tuning inherits it.
- Training resumes from `checkpoint/pretrain_state.pt` or `finetune_state.pt` after a preemption.

Fixed settings (defaults for training are at the top of `windowed_training.py`):

| Setting | Value | Reason |
|---|---|---|
| `n_heads` | 4 | selected for all datasets in Thermal-GEMs |
| feed-forward width | 4 x `d_model` | Vaswani et al. |
| layer norm | before each block | trains without careful warm-up |
| `windows_per_pass` | 1024 for `fs_*` | the largest network does not fit in 24 GB of GPU memory at the default of 4096 |
| dropout | none | Thermal-GEMs selected 0 to 0.04; there are millions of training windows |
| loss | mean absolute error | the tuning metric; squared error follows the extreme temperatures of the PRBS and ramp sources |

## Tuning

Random search, at most 100 trials and 4 h on 2 GPUs per fit group. Weak trials are stopped early. Learning rate and weight
decay are sampled log-uniformly.

| Setting | Zero-shot (`zs_*`) | Few-shot (`fs_*`) |
|---|---|---|
| `num_layers` | 1, 2, 3, 4 | from the zero-shot network |
| `d_model` | 64, 128, 256, 384 | from the zero-shot network |
| `learning_rate` | 1e-4 to 1e-2 | 1e-5 to 1e-2 |
| `batch_size` | 32, 64, 128, 256 | 32, 64, 128, 256 |
| `weight_decay` | 1e-4 to 1e-1 | 1e-4 to 1e-1 |

## Usage

In a Slurm job with one GPU, from the repository root:

```bash
cd models/generalized_transformer && bash setup_env.sh   # links to ../generalized_lstm/.venv; build that first
cd ../..
P=models/generalized_transformer/.venv/bin/python
$P models/generalized_transformer/optimize_parameters.py --config-path models/generalized_transformer/tuning_config/config_buildings_zs_h96.yaml --ray-results-dir <directory on /gscratch>
$P models/generalized_transformer/run_profile.py models/generalized_transformer/config/config_buildings_zs_h96.yaml --sources 0
$P models/generalized_transformer/run.py models/generalized_transformer/config/config_buildings_zs_h96.yaml --split validation --subset
```

Each benchmark pair has its own fit and checkpoint. A few-shot pair starts from the zero-shot pair with the same forecast inputs and source data. Run that pair first with the same `--run-id`, use its best tuning checkpoint, or set `model.zero_shot_checkpoint_dir` explicitly.

Tests: `python -m pytest test_generalized_transformer.py` in this folder and `python -m pytest test/test_windowed_training.py` in the root.
