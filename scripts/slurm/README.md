# Slurm jobs for CTF4Buildings

`submit.py` submits tuning, profiling and full-evaluation jobs. Run it on the login node, from the repository root:

```bash
S="$PWD/.venv/bin/python $PWD/scripts/slurm"     # used as: $S/submit.py ...
```

- Name models as in `resources.yaml` (`arx sindyc wsindyc rc_3r2c lstm transformer tide chronos2 timesfm tabpfn tabpfn-ts`, or `all`).
  `timesfm` selects TimesFM-3.0 and `tabpfn` selects TabPFN-Direct. Add preset groups after a colon, for example `lstm:zs_h96,fs_RW_h96`.
  For a model with task-specific fits, each preset expands to one job chain per pair. A suffix such as `lstm:zs_h96_pair5` selects one pair.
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

- Every search gets at most 4 h and `n_trials` trials (100 for the tuned models), whichever comes first. The time budget
  of the trials is 10 minutes less than the walltime. An interrupted search continues with the budget it has left.
- **Weak trials stop early** (LSTM, Transformer, TiDE). At 20% and 60% of the training steps, a trial goes on only if its
  held-out MAE is among the best third of the trials that got there. The first 3 trials there always go on. The
  held-out data are part of the training data, never the validation data.
- **No trial is lost at the end.** From its second evaluation on, a trial of these models projects when it would finish,
  validation included, and stops itself if that is too late. The other models start no trial that would not fit
  (1.2 x the longest trial so far).
- Stopped trials are never selected, but count as trials. The tuned config lists how many completed, stopped early, ran
  out of time or failed, and the time and GPU-hours of the search.
- **Weights:** a search keeps the model weights of its best trial only. Scores, settings and logs of all trials stay in
  `results/tune_results/.../<run ID>/trials/` and `results/buildings/<model>/validation/<trial>/`.
- The LSTM, Transformer and TiDE run two trials at once, on 2 GPUs. `--gpus 1 --cpus 4 --mem 20G` runs one at a time.
- The best config goes to `results/buildings/<model>/tuned/<fit-group>.yaml` once the job has succeeded. Pair-specific artifacts use names such as `zs_h96_pair5.yaml`. To replace an
  existing one, give `--retune`. `--test-run` keeps it in the log folder.
- Few-shot fits of the LSTM, Transformer and TiDE start from the tuned checkpoint of the matching zero-shot pair. Submit
  both together, tune the zero-shot pair first, or give `--after JOBID` if its job is already waiting. All tuning uses clean weather.

## Profile

```bash
$S/submit.py profile arx:fs_PI_h96 --partition cpu-g2
$S/submit.py profile lstm:zs_h96 --sources 0
```

Timings go to `results/buildings/<model>/profile/<fit-group>.json`.

## Full

```bash
$S/submit.py full lstm --rehearse                                    # Oct-Dec data, 64 tuning buildings, 2 shards
$S/submit.py full lstm                                               # prints the plan, submits nothing
$S/submit.py full lstm --submit-full                                 # READS THE PRIVATE YEAR-2 DATA
```

- Each zero-shot fit group has a fit job, a prediction array over building shards, and a merge job. Few-shot fits and predictions run in each building shard before merge. A job starts only if its dependency succeeded.
- Settings come from `config/`, updated with the tuned ones. A group that is not tuned is refused, unless
  `--allow-untuned` is given (a rehearsal only prints a note).
- To queue full jobs while tuning is still running, give `--tune-from scripts/slurm/logs/<submission>/jobs.json`.
  Each fit waits for its tuning job and uses the best settings saved by that submission.
- Scores go to `results/buildings/<model>/<run ID>/pair<N>/evaluation_results.yaml`.
- The windows have the dataset's stride (1), or the model setting `test_stride`, e.g. `--set test_stride=7`.
- TimesFM-3.0 and both TabPFN variants use stride 35. Score the other models at that stride to compare the full set.
- The full-job presets request at most 4 hours per job. Neural fits save their training state so they can resume with the same run ID and shard count.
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
