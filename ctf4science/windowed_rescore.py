r"""Score the saved predictions of a full run again on a coarser stride, without running the model.

A model that is too slow for the dataset's stride is evaluated on fewer windows (``model.test_stride``). To
compare another model with it, score that model's predictions on the same windows::

    python -m ctf4science.windowed_rescore results/buildings/MODEL/RUN_ID --stride 35

This writes ``evaluation_results_stride35.yaml`` and ``per_building_stride35.csv`` next to the normal scores of
every pair. A run on the test year needs ``--allow-test``, because the truth is read again.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ctf4science.data_module import _get_windowed_pair, _window_params, get_config
from ctf4science.windowed_runner import (
    _data_files,
    _EvalSet,
    _load_group_data,
    _metrics,
    _per_building_csv,
    _score_set,
    _shard_columns,
    _Task,
    _write_atomic,
    _write_yaml,
)


def _read_pair_configs(run_dir: Path) -> dict[int, dict[str, Any]]:
    r"""Return the saved config of every scored pair of a run."""
    configs = {}
    for path in run_dir.glob("pair*/config.yaml"):
        config = yaml.safe_load(path.read_text())
        if "shards" not in config.get("run", {}):
            raise ValueError(f"{path} does not say how the run was split; repeat its merge step first")
        configs[int(path.parent.name.removeprefix("pair"))] = config
    if not configs:
        raise FileNotFoundError(f"No scored pairs (pair*/config.yaml) in {run_dir}")
    return dict(sorted(configs.items()))


def _make_task(run_dir: Path, config: dict[str, Any]) -> _Task:
    r"""Describe a saved run, so that its data can be loaded in the same way again."""
    model_config = {key: value for key, value in config.items() if key != "run"}
    return _Task(
        config=model_config,
        dataset_config=get_config(config["dataset"]["name"]),
        dataset_name=config["dataset"]["name"],
        model_class=object,  # no model is run
        split=config["run"]["split"],
        root=run_dir,
        stride=config["run"]["stride"],
        subset=config["run"]["subset"],
    )


def _check_data(task: _Task, group_name: str) -> None:
    r"""Raise if the data files have changed since the predictions were made."""
    fingerprint = json.loads((task.root / group_name / "fingerprint.json").read_text())
    if fingerprint["files"] != _data_files(task, group_name):
        raise ValueError(f"{group_name}: the data files have changed since this run")


def _sum_errors(task: _Task, group_name: str, eval_set: _EvalSet, n_shards: int, keep_every: int):
    r"""Sum the errors of all buildings over every `keep_every`-th saved window."""
    pair = _get_windowed_pair(task.dataset_config, task.dataset_name, eval_set.pair_ids[0])
    params = _window_params(task.dataset_config, pair, task.stride)
    parts = []
    for index in range(n_shards):
        columns = _shard_columns(eval_set.series.shape[1], (index, n_shards))
        shard = replace(eval_set, series=eval_set.series[:, columns])
        shard_dir = task.root / group_name / f"shard_{index}of{n_shards}"
        parts.append(_score_set(task, shard, params, shard_dir, keep_every))
    sums = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    sums["building_id"] = np.array(eval_set.building_ids)
    return sums


def rescore(run_dir: str | Path, stride: int, allow_test: bool = False) -> dict[int, dict[str, float]]:
    r"""Score the saved predictions of a run on every window that a larger stride would have.

    Parameters
    ----------
    run_dir : str or Path
        Run directory of `ctf4science.windowed_runner.run_test`, with merged results.
    stride : int
        New stride, a multiple of the run's stride.
    allow_test : bool, optional
        Allow reading the private test year. Default is ``False``.

    Returns
    -------
    dict
        Scores of every pair, also written to ``pair{id}/evaluation_results_stride{stride}.yaml``.

    Raises
    ------
    PermissionError
        If the run used the test split and `allow_test` is False.
    ValueError
        If `stride` is not a multiple of the run's stride, or the data have changed since the run.
    """
    run_dir = Path(run_dir).resolve()
    configs = _read_pair_configs(run_dir)
    for pair_id, config in configs.items():
        run = config["run"]
        if run["split"] == "test" and not allow_test:
            raise PermissionError("Refusing to read the test year without --allow-test")
        if stride < 1 or stride % run["stride"] != 0:
            raise ValueError(f"Stride {stride} is not a multiple of the stride {run['stride']} of pair {pair_id}")

    # Pairs of one group share data and settings, so load them together
    groups: dict[str, list[int]] = {}
    for pair_id, config in configs.items():
        groups.setdefault(config["run"]["group"], []).append(pair_id)

    scores = {}
    for group_name, pair_ids in groups.items():
        run = configs[pair_ids[0]]["run"]
        task = _make_task(run_dir, configs[pair_ids[0]])
        _check_data(task, group_name)
        # A setting-independent model has predictions for zero-shot pairs only; few-shot pairs take their scores
        source = {p: configs[p]["run"].get("scores_copied_from_pair", p) for p in pair_ids}
        _, eval_sets = _load_group_data(task, sorted(set(source.values())), need_train=False)
        for eval_set in eval_sets:
            sums = _sum_errors(task, group_name, eval_set, run["shards"], stride // run["stride"])
            for pair_id in (p for p in pair_ids if source[p] in eval_set.pair_ids):
                pair = _get_windowed_pair(task.dataset_config, task.dataset_name, pair_id)
                scores[pair_id] = _metrics(sums, pair["metrics"])
                pair_dir = run_dir / f"pair{pair_id}"
                _write_yaml(pair_dir / f"evaluation_results_stride{stride}.yaml", scores[pair_id])
                _write_atomic(pair_dir / f"per_building_stride{stride}.csv", _per_building_csv(sums))
    return dict(sorted(scores.items()))


def main(argv: Sequence[str] | None = None) -> None:
    r"""Command-line entry point."""
    parser = argparse.ArgumentParser(description="Score the saved predictions of a full run on a coarser stride")
    parser.add_argument("run_dir", type=Path, help="results/{dataset}/{model}/{run_id}")
    parser.add_argument("--stride", type=int, required=True, help="a multiple of the run's stride")
    parser.add_argument("--allow-test", action="store_true", help="allow reading the private test year")
    args = parser.parse_args(argv)
    for pair_id, scores in rescore(args.run_dir, args.stride, args.allow_test).items():
        print(f"pair {pair_id}: " + ", ".join(f"{name}={value:.6g}" for name, value in scores.items()))


if __name__ == "__main__":
    main()
