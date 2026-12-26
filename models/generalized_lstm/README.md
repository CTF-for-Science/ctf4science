# Generalized LSTM

One LSTM pretrained on all source buildings, after Koch et al., [Thermal-GEMs](https://arxiv.org/abs/2604.16443), and
Raisch et al., [GenTL](https://arxiv.org/abs/2501.13703). It reads the lookback (weather, `u`, indoor temperature) and, for
horizon 96, continues over the known covariates of the forecast period; a linear layer gives the temperature change at each
forecast step. For horizon 1 it reads the state after the lookback.

Only the `buildings` dataset is supported. The training procedure is shared by the generalized LSTM, Transformer and TiDE
and lives in `ctf4science/windowed_training.py`; this folder only defines the network.

## Training

- **Zero-shot (`zs_h1`, `zs_h96`):** AdamW on windows drawn uniformly over all source buildings and start times, with
  linear warm-up, cosine decay and gradient clipping. 10% of the training buildings, in all their excitations, are kept for
  early stopping; the validation split is never used for it.
- **Few-shot (`fs_*`):** one copy of the zero-shot network per target building, all parameters adjusted on its Oct-Dec data. All
  copies are trained in the same steps on one GPU. The last 2 weeks of each building's training data decide when its copy
  stops; the unchanged zero-shot network is a candidate too. Known issue: single buildings' results still change slightly
  with how the buildings are sharded.
- **Scaling:** inputs are z-scored per channel with the training buildings' statistics. The output is the change from the last seen
  indoor temperature, divided by its root mean square, so an untrained network is the persistence forecast.
- **Without future `u`:** set `future_u: false` in the zero-shot config. Fine-tuning inherits it.
- Training resumes from `checkpoint/pretrain_state.pt` or `finetune_state.pt` after a preemption.

Fixed settings (defaults for training are at the top of `windowed_training.py`):

| Setting | Value | Reason |
|---|---|---|
| dropout | none | Thermal-GEMs selected 0 to 0.04; there are millions of training windows |
| loss | mean absolute error | the tuning metric; squared error follows the extreme temperatures of the PRBS and ramp sources |

## Tuning

Random search, at most 100 trials and 4 h on 2 GPUs per fit group. Weak trials are stopped early. Learning rate and weight
decay are sampled log-uniformly.

| Setting | Zero-shot (`zs_*`) | Few-shot (`fs_*`) |
|---|---|---|
| `num_layers` | 1, 2, 3, 4 | from the zero-shot network |
| `hidden_size` | 64, 128, 256, 512 | from the zero-shot network |
| `learning_rate` | 1e-4 to 1e-2 | 1e-5 to 1e-2 |
| `batch_size` | 32, 64, 128, 256, 512 | 32, 64, 128, 256 |
| `weight_decay` | 1e-4 to 1e-1 | 1e-4 to 1e-1 |

## Usage

In a Slurm job with one GPU, from the repository root:

```bash
cd models/generalized_lstm && sbatch setup_env.sh
cd ../..
P=models/generalized_lstm/.venv/bin/python
$P models/generalized_lstm/optimize_parameters.py --config-path models/generalized_lstm/tuning_config/config_buildings_zs_h96.yaml --ray-results-dir <directory on /gscratch>
$P models/generalized_lstm/run_profile.py models/generalized_lstm/config/config_buildings_zs_h96.yaml --sources 0
$P models/generalized_lstm/run.py models/generalized_lstm/config/config_buildings_zs_h96.yaml --split validation --subset
```

Each benchmark pair has its own fit and checkpoint. A few-shot pair starts from the zero-shot pair with the same forecast inputs and source data. Run that pair first with the same `--run-id`, use its best tuning checkpoint, or set `model.zero_shot_checkpoint_dir` explicitly.

Tests: `python -m pytest test_generalized_lstm.py` in this folder and `python -m pytest test/test_windowed_training.py` in the root.
