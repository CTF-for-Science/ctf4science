# Slurm jobs for CTF4Buildings

`submit.py` submits tuning, profiling and full-evaluation jobs. Run it on the login node, from the repository root:

```bash
S="$PWD/.venv/bin/python $PWD/scripts/slurm"     # used as: $S/submit.py ...
```

- Name models as in `resources.yaml` (`arx sindyc rc_3r2c lstm transformer tide chronos2 timesfm tabpfn`, or `all`). Add
  fit groups after a colon: `lstm:zs_h96,fs_RW_h96`. Without groups, every group with a config file is submitted.
- `--dry-run` prints the exact `sbatch` commands and submits nothing.
- Resources come from `resources.yaml`. `--partition`, `--account`, `--exclude`, `--gpus`, `--cpus`, `--mem`, `--time` and `--shards`
  override them for all jobs of the call. `--set KEY=VALUE` changes a model setting.
- Each call gets a folder in `logs/` (ignored by git) with copies of the configs, the output of the jobs and the scores.

## Tune

```bash
$S/submit.py tune arx:fs_PI_h96 sindyc:fs_PI_h96 rc_3r2c:fs_PI_h96 --partition cpu-g2
$S/submit.py tune lstm:zs_h96 transformer:zs_h96 tide:zs_h96
$S/submit.py tune tide:zs_h96,fs_PI_h96                              # few-shot waits for zero-shot
$S/submit.py tune lstm:zs_h1 --test-run --time 0:15:00 --budget-minutes 4 --set max_steps=1000   # quick test
```

- The walltime is at most 4 h. The tuner's time budget is 15 minutes less, and it starts no trial that would not fit.
  `n_trials` in a tuning config also limits the number of trials.
- The LSTM, Transformer and TiDE run two trials at once, on 2 GPUs. `--gpus 1 --cpus 4 --mem 20G` runs one at a time.
- The best config goes to `results/buildings/<model>/tuned/<group>.yaml` once the job has succeeded. To replace an
  existing one, give `--retune`. `--test-run` keeps it in the log folder.
- Few-shot groups of the LSTM, Transformer and TiDE start from the tuned zero-shot model with the same horizon. Submit
  both together, tune the zero-shot group first, or give `--after JOBID` if its job is already waiting.

## Profile

```bash
$S/submit.py profile arx:fs_PI_h96 --partition cpu-g2
$S/submit.py profile lstm:zs_h96 --sources 0
```

Timings go to `results/buildings/<model>/profile/<group>.json`.

## Full

```bash
$S/submit.py full lstm --rehearse                                    # Oct-Dec data, 64 tuning buildings, 2 shards
$S/submit.py full lstm                                               # prints the plan, submits nothing
$S/submit.py full lstm --submit-full                                 # READS THE PRIVATE YEAR-2 DATA
```

- Zero-shot groups: one fit job, an array of building shards for prediction, a merge job. Few-shot models are fitted per
  building, so there every array task fits and predicts its own shard. A job starts only if the one before it succeeded.
- Settings come from `config/`, updated with the tuned ones. A group that is not tuned is refused, unless
  `--allow-untuned` is given (a rehearsal only prints a note).
- Scores go to `results/buildings/<model>/<run ID>/pair<N>/evaluation_results.yaml`.
- The windows have the dataset's stride (1), or the model setting `test_stride`, e.g. `--set test_stride=7`.
- To score saved predictions on a coarser stride, for a fair comparison with such a model, submit
  `.venv/bin/python -m ctf4science.windowed_rescore RUN_DIR --stride 7` as a small CPU job (1 CPU, 8 GB). It writes
  `evaluation_results_stride7.yaml` next to the normal scores. Runs on year 2 also need `--allow-test`.

## Status, preempted and failed jobs

```bash
$S/status.py                    # last 10 submissions: state and best score
$S/status.py --all
```

- `ckpt-all` jobs can be preempted. Slurm then puts them back in the queue and they continue where they stopped.
- To continue a full run that failed or ran out of time, repeat the command with `--run-id <run ID>` and the same
  `--shards`: finished chunks are skipped. The same works for a tuning run that was cut off.
- If a job fails, the jobs that depend on it are cancelled.
