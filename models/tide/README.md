# Generalized TiDE

The Time-series Dense Encoder ([Das et al.](https://arxiv.org/abs/2304.08424)) trained like the generalized LSTM. For horizon 1
the covariates of the forecast period are left out.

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
| `temporal_width` | 4 | fixed in the paper |
| `decoder_output_dim` | 8 | most common choice in the paper |
| `temporal_hidden` | 128 | most common choice in the paper |
| `max_steps` | 80,000 for `zs_*` | the best trials were still improving at the default of 40,000 |
| decoder hidden size, layers | as the encoder | the search space has one size and one layer count |
| layer norm | on, except after the temporal decoder | over that block's single output it would return a constant |
| reversible instance norm | off | inputs and outputs are already relative to the last seen temperature |
| dropout | none | Thermal-GEMs selected 0 to 0.04; there are millions of training windows |
| loss | mean absolute error | the tuning metric; squared error follows the extreme temperatures of the PRBS and ramp sources |

## Tuning

Random search, at most 100 trials and 4 h on 2 GPUs per fit group. Weak trials are stopped early. Learning rate and weight
decay are sampled log-uniformly.

| Setting | Zero-shot (`zs_*`) | Few-shot (`fs_*`) |
|---|---|---|
| `num_layers` | 1, 2, 3, 4 | from the zero-shot network |
| `hidden_size` | 128, 256, 512, 1024 | from the zero-shot network |
| `learning_rate` | 1e-4 to 1e-2 | 1e-5 to 1e-2 |
| `batch_size` | 32, 64, 128, 256, 512 | 32, 64, 128, 256 |
| `weight_decay` | 1e-4 to 1e-1 | 1e-4 to 1e-1 |

## Usage

In a Slurm job with one GPU, from the repository root:

```bash
cd models/tide && bash setup_env.sh   # links to ../generalized_lstm/.venv; build that first
cd ../..
P=models/tide/.venv/bin/python
$P models/tide/optimize_parameters.py --config-path models/tide/tuning_config/config_buildings_zs_h96.yaml --ray-results-dir <directory on /gscratch>
$P models/tide/run_profile.py models/tide/config/config_buildings_zs_h96.yaml --sources 0
$P models/tide/run.py models/tide/config/config_buildings_zs_h96.yaml --split validation --subset
```

Each benchmark pair has its own fit and checkpoint. A few-shot pair starts from the zero-shot pair with the same forecast inputs and source data. Run that pair first with the same `--run-id`, use its best tuning checkpoint, or set `model.zero_shot_checkpoint_dir` explicitly.

Tests: `python -m pytest test_tide.py` in this folder and `python -m pytest test/test_windowed_training.py` in the root.
