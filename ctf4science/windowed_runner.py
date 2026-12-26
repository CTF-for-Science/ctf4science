r"""Run a windowed forecasting model (dataset ``buildings``) through fitting, prediction and scoring.

A model is a class with ``fit(train_data)`` and ``predict(lookback, covariates, buildings)``;
everything else happens here, so that every model is trained and scored on the same data:

* `run_test`: full training and evaluation on the test year (or, with ``--split validation``, on Oct-Dec data);
* `run_validation`: one tuning trial on the tuning split;
* `run_profile`: timings of ``fit`` and ``predict`` on a small slice of the tuning split.

Pairs that share training files and horizon form a fit group (`FitGroup`): the model is fitted once and
predicts each pair separately. A class with ``fit_each_pair = True`` instead gets a fresh fit for each pair.
Predictions are written chunk by chunk, and finished chunks are skipped, so a
requeued job continues where it stopped.

Command-line options of ``run.py`` (read by `run_test`)::

    run.py CONFIG [--split {test,validation}] [--allow-test] [--subset] [--run-id ID]
                  [--stage {all,fit,predict}] [--shard I/N] [--merge N]
"""

import argparse
import contextlib
import copy
import hashlib
import inspect
import io
import json
import os
import re
import resource
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ctf4science import trial_control
from ctf4science.data_module import (
    _covariate_mode,
    _covariate_series,
    _forecast_windows,
    _get_windowed_pair,
    _load_data_file,
    _load_test_series,
    _load_validation_series,
    _noisy_weather_name,
    _window_params,
    _window_starts,
    get_config,
    load_building_ids,
    parse_pair_ids,
)
from ctf4science.eval_module import (
    LOWER_IS_BETTER_NONFINITE_SCORE,
    LOWER_IS_BETTER_SCORE_MAX,
    LOWER_IS_BETTER_SCORE_MIN,
    scores_from_error_sums,
    windowed_error_sums,
)

top_dir = Path(__file__).parent.parent

DEFAULT_PREDICT_WINDOWS = 512
DEFAULT_PREDICT_BUILDINGS = 16
DEFAULT_VALIDATION_STRIDE = 25
DEFAULT_VALIDATION_ROWS = 2688
# Strides for which run_profile estimates the prediction time of the test year
PROFILE_STRIDES = (1, 7, 35)

# Scripts whose command line belongs to this module when a run function gets no explicit `argv`
_ENTRY_SCRIPTS = ("run.py", "run_opt.py", "run_profile.py")
# Model settings that do not change what is fitted or predicted
_NOT_IN_FINGERPRINT = ("batch_id", "n_trials")


@dataclass
class FitGroup:
    r"""Pairs that share one fitted model.

    Attributes
    ----------
    name : str
        ``zs_h1``, ``zs_h96``, ``fs_PI_h1``, ``fs_RW_h1``, ``fs_PI_h96`` or ``fs_RW_h96``.
        For models that fit each pair separately, the name ends in ``_pair{id}``.
    pair_ids : list of int
        Pairs predicted with the fitted model.
    horizon : int
        Forecast steps per window.
    few_shot : bool
        Whether training includes the target buildings' own Oct-Dec data.
    excitation : str or None
        ``'PI'`` or ``'RW'`` for few-shot groups, otherwise None.
    checkpoint_dir : Path
        Existing directory for the model's resumable state.
    zero_shot_dir : Path or None
        For few-shot groups, the ``checkpoint_dir`` of the matching zero-shot group, if there is one.
    """

    name: str
    pair_ids: list[int]
    horizon: int
    few_shot: bool
    excitation: str | None
    checkpoint_dir: Path
    zero_shot_dir: Path | None = None


@dataclass
class _EvalSet:
    r"""Continuous series to forecast, shared by all pairs that have the same inputs and truth."""

    key: str
    context: str  # evaluation sets of a group with the same context have identical lookback windows
    pair_ids: list[int]
    series: np.ndarray  # (T, B, C)
    covariates: np.ndarray | None  # (T, B, n_covariates)
    first_step: int  # step (CSV time / delta_t) of row 0
    building_ids: list[str]


@dataclass
class _Task:
    r"""One model run on one split: everything the fit and predict stages need to know."""

    config: dict[str, Any]
    dataset_config: dict[str, Any]
    dataset_name: str
    model_class: type
    split: str  # "tuning", "validation" or "test"
    root: Path
    stride: int | None = None
    subset: bool = False
    shard: tuple[int, int] = (0, 1)
    max_buildings: int | None = None  # run_profile only
    max_rows: int | None = None  # run_profile only

    @property
    def model_config(self) -> dict[str, Any]:
        return self.config["model"]

    @property
    def fit_each_pair(self) -> bool:
        return getattr(self.model_class, "fit_each_pair", False)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _write_atomic(path: Path, data: bytes) -> None:
    r"""Write a file under a temporary name and rename it, so that readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as f:
        f.write(data)
    os.chmod(f.name, 0o644)
    os.replace(f.name, path)


def _write_yaml(path: Path, content: dict[str, Any]) -> None:
    _write_atomic(path, yaml.safe_dump(content, sort_keys=False).encode())


def _write_arrays(path: Path, **arrays: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    _write_atomic(path, buffer.getvalue())


def _load_run_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    for section in ("dataset", "model"):
        if section not in config:
            raise ValueError(f"{config_path}: missing section {section!r}")
    if "name" not in config["model"]:
        raise ValueError(f"{config_path}: missing model.name")
    config.pop("hyperparameters", None)
    return config


def _folder_name(value: Any, setting: str) -> str:
    r"""Return a setting that names a results folder; reject anything that could lead to another folder."""
    name = str(value)
    if not re.fullmatch(r"\w[\w.+ -]*", name):
        raise ValueError(f"{setting} {name!r} is not usable as a folder name")
    return name


def _model_root(config: dict[str, Any]) -> Path:
    dataset_name = _folder_name(config["dataset"]["name"], "dataset.name")
    return top_dir / "results" / dataset_name / _folder_name(config["model"]["name"], "model.name")


def _argv(argv: Sequence[str] | None) -> list[str]:
    r"""Return the options to parse: `argv`, or the command line of a model's run script, or none."""
    if argv is not None:
        return list(argv)
    return sys.argv[1:] if Path(sys.argv[0]).name in _ENTRY_SCRIPTS else []


def _parse_shard(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)/(\d+)", text)
    if match is None or not int(match[1]) < int(match[2]):
        raise argparse.ArgumentTypeError(f"expected I/N with 0 <= I < N, got {text!r}")
    return int(match[1]), int(match[2])


def _positive_int(config: dict[str, Any], key: str, default: int) -> int:
    value = config.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"model.{key} must be a positive integer, got {value!r}")
    return value


# ---------------------------------------------------------------------------
# Fit groups and data
# ---------------------------------------------------------------------------
def group_pairs(dataset_name: str, pair_ids: list[int], *, fit_each_pair: bool = False) -> list[tuple[str, list[int]]]:
    r"""Sort pairs into fit groups: pairs with the same training files and horizon share a group.

    Parameters
    ----------
    dataset_name : str
        Name of a windowed dataset.
    pair_ids : list of int
        Pairs to group.
    fit_each_pair : bool, optional
        Place each pair in its own group instead of grouping by training files and horizon.

    Returns
    -------
    list of (str, list of int)
        Group name and its pairs. Zero-shot groups come first, because few-shot fits may start from them.
    """
    config = get_config(dataset_name)
    groups: dict[str, list[int]] = {}
    for pair_id in pair_ids:
        pair = _get_windowed_pair(config, dataset_name, pair_id)
        name = _group_name(pair, fit_each_pair=fit_each_pair)
        groups.setdefault(name, []).append(pair_id)
    return sorted(groups.items(), key=lambda item: not item[0].startswith("zs_"))


def _group_name(pair: dict[str, Any], *, fit_each_pair: bool = False) -> str:
    excitation = _excitation(pair)
    base = f"zs_h{pair['horizon']}" if excitation is None else f"fs_{excitation}_h{pair['horizon']}"
    return f"{base}_pair{pair['id']}" if fit_each_pair else base


def _excitation(pair: dict[str, Any]) -> str | None:
    r"""Return the excitation of a few-shot pair's target file, None for a zero-shot pair."""
    if len(pair["train"]) == 1:
        return None
    match = re.match(r"targets_([A-Za-z]+)_", pair["train"][1])
    if match is None:
        raise ValueError(f"pair_id {pair['id']}: cannot read the excitation from {pair['train'][1]!r}")
    return match[1]


def _zero_shot_twin(dataset_config: dict[str, Any], dataset_name: str, pair_id: int) -> int:
    r"""Return the zero-shot pair with the same test inputs as a pair (itself if it is zero-shot)."""
    pair = _get_windowed_pair(dataset_config, dataset_name, pair_id)

    def inputs(p: dict[str, Any]) -> tuple:
        return p["test"], p["horizon"], p.get("covariates", "none"), p.get("noisy_weather")

    for other in dataset_config["pairs"]:
        if "horizon" in other and len(other["train"]) == 1 and inputs(other) == inputs(pair):
            return other["id"]
    raise ValueError(f"pair_id {pair_id} of {dataset_name} has no zero-shot pair with the same test inputs")


def _shard_columns(n_columns: int, shard: tuple[int, int]) -> np.ndarray:
    index, count = shard
    if count > n_columns:
        raise ValueError(f"{count} shards for only {n_columns} buildings")
    return np.array_split(np.arange(n_columns), count)[index]


def _full_run_stride(config: dict[str, Any], dataset_config: dict[str, Any]) -> int:
    r"""Return the stride of a full run: the dataset's, or ``model.test_stride`` for a model too slow for that.

    ``test_stride`` must be a multiple of the dataset's stride: the model then
    forecasts a subset of the windows of all other models, and their scores
    can be compared on that subset (see `ctf4science.windowed_rescore`).
    """
    dataset_stride = dataset_config["evaluation_params"]["stride"]
    stride = _positive_int(config["model"], "test_stride", dataset_stride)
    if stride % dataset_stride != 0:
        raise ValueError(f"model.test_stride must be a multiple of the dataset's stride {dataset_stride}, got {stride}")
    return stride


def _load_group_data(task: _Task, pair_ids: list[int], need_eval: bool = True, need_train: bool = True):
    r"""Load the training data and the evaluation sets of one fit group.

    Returns
    -------
    train_data : list of ndarray
        As passed to ``fit``. With shards, the targets of few-shot groups are
        limited to the shard's buildings; the sources are always complete.
        With ``need_train=False``, the test split leaves this list empty.
    eval_sets : list of _EvalSet
        Limited to the shard's buildings; empty if `need_eval` is False.
    """
    name = task.dataset_name
    dataset_dir = top_dir / "data" / name
    start_index = task.dataset_config["metadata"]["matrix_start_index"]
    covariate_channels = task.dataset_config["evaluation_params"]["covariate_channels"]
    building_ids = load_building_ids(name)
    n_val_rows = task.model_config.get("n_val_rows", DEFAULT_VALIDATION_ROWS)
    train_data: list[np.ndarray] | None = None
    if task.split == "test" and not need_train:
        train_data = []
    eval_sets: dict[str, _EvalSet] = {}

    for pair_id in pair_ids:
        pair = _get_windowed_pair(task.dataset_config, name, pair_id)
        mode = _covariate_mode(pair, name)
        excitation = _excitation(pair)
        # Zero-shot pairs are tuned on held-out sources, where PI and RW pairs have the same inputs and truth
        tuned_on_sources = task.split == "tuning" and excitation is None
        file_stem = Path(pair["test"]).stem.rsplit("_", 1)[0]  # e.g. targets_PI
        key = f"{'sources' if tuned_on_sources else file_stem}_{mode}"
        if key in eval_sets:
            eval_sets[key].pair_ids.append(pair_id)
            continue
        if not need_eval and train_data is not None:
            continue

        noisy = None
        if task.split == "test":
            if train_data is None:
                train_data = [_load_data_file(dataset_dir / "train" / f) for f in pair["train"]]
            if not need_eval:
                continue
            series, noisy = _load_test_series(task.dataset_config, pair, name)
            file_name, first_row, columns = pair["test"], 0, list(range(series.shape[1]))
        else:
            # "validation" forecasts the end of the targets' Oct-Dec data for every pair. A zero-shot pair trains on
            # sources only, so its series is loaded through the few-shot pair with the same test inputs.
            loaded_pair = pair
            if task.fit_each_pair and task.split == "tuning" and mode == "noisy":
                # Tune each pair independently on clean weather. Forecast errors are introduced at evaluation.
                loaded_pair = {**pair, "covariates": "exact"}
                loaded_pair.pop("noisy_weather", None)
            if task.split == "validation" and excitation is None:
                loaded_pair = next(
                    p
                    for p in task.dataset_config["pairs"]
                    if len(p["train"]) == 2 and p["test"] == pair["test"] and _covariate_mode(p, name) == mode
                )
            holdout = None if task.subset else task.model_config.get("n_holdout", 45)
            split = _load_validation_series(
                task.dataset_config,
                loaded_pair,
                name,
                holdout,
                n_val_rows,
                task.model_config.get("validation_seed", 0),
                task.subset,
            )
            if train_data is None:
                train_data = split["train_data"][: len(pair["train"])]
            series, noisy = split["truth"], split["noisy_weather"]
            file_name, first_row, columns = split["file"], split["first_row"], split["columns"]

        if task.max_buildings is not None:
            series, columns = series[:, : task.max_buildings], columns[: task.max_buildings]
            noisy = None if noisy is None else noisy[:, : task.max_buildings]
        if task.max_rows is not None:
            series, noisy = series[: task.max_rows], None if noisy is None else noisy[: task.max_rows]
        mine = _shard_columns(series.shape[1], task.shard)
        if task.shard[1] > 1:
            series, noisy = series[:, mine], None if noisy is None else noisy[:, mine]
        covariates = None if mode == "none" else _covariate_series(series, noisy, covariate_channels)
        ids = building_ids["sources" if tuned_on_sources else file_stem]
        eval_sets[key] = _EvalSet(
            key=key,
            context="sources" if tuned_on_sources else file_stem,
            pair_ids=[pair_id],
            series=series,
            covariates=covariates,
            first_step=start_index[file_name] + first_row,
            building_ids=[ids[columns[i]] for i in mine],
        )

    assert train_data is not None
    if len(train_data) == 2:
        if task.max_buildings is not None:
            train_data[1] = train_data[1][:, : task.max_buildings]
        if task.shard[1] > 1:
            train_data[1] = train_data[1][:, _shard_columns(train_data[1].shape[1], task.shard)]
    for array in train_data:
        array.flags.writeable = False
    return train_data, list(eval_sets.values())


# ---------------------------------------------------------------------------
# Run directory, fingerprint
# ---------------------------------------------------------------------------
def _data_files(task: _Task, group_name: str) -> dict[str, list[int]]:
    r"""Return size and modification time of the data files that a fit group reads."""
    data_dir = top_dir / "data" / task.dataset_name
    # Rescoring has the recorded group name but does not instantiate a model.
    pairs = [
        p
        for p in task.dataset_config["pairs"]
        if "horizon" in p and group_name in (_group_name(p), _group_name(p, fit_each_pair=True))
    ]
    names = set()
    for p in pairs:
        names |= {f"train/{f}" for f in p["train"]}
        if task.split == "test":
            names |= {f"test/{p[k]}" for k in ("test", "noisy_weather") if k in p}
        elif "noisy_weather" in p and (task.split != "tuning" or not task.fit_each_pair):
            names |= {f"train/{_noisy_weather_name(f)}" for f in p["train"][-1:]}
    if task.split == "validation":
        # Zero-shot groups are evaluated on the targets' Oct-Dec files
        names |= {f"train/{f}" for f in task.dataset_config["metadata"]["matrix_shapes"]}
    files = {}
    for name in sorted(names):
        path = data_dir / name
        if path.exists():
            files[name] = [path.stat().st_size, path.stat().st_mtime_ns]
    return files


def _fingerprint(task: _Task, group_name: str) -> dict[str, Any]:
    r"""Describe everything that finished chunks and checkpoints depend on."""
    model = {k: v for k, v in task.model_config.items() if k not in _NOT_IN_FINGERPRINT}
    source = Path(inspect.getfile(task.model_class))
    return {
        "model": json.loads(json.dumps(model, sort_keys=True, default=str)),
        "split": task.split,
        "subset": task.subset,
        "stride": task.stride,
        "evaluation_params": task.dataset_config["evaluation_params"],
        "files": _data_files(task, group_name),
        "code": hashlib.sha256(source.read_bytes()).hexdigest()[:16],
    }


def _check_fingerprint(task: _Task, group_dir: Path, group_name: str) -> None:
    r"""Make sure that existing results in `group_dir` belong to this configuration.

    A mismatch is an error, and nothing is deleted. The one exception is a
    full run whose model code has changed, for example in a comment: it only
    warns, so that a requeued job can finish.
    """
    path = group_dir / "fingerprint.json"
    current = _fingerprint(task, group_name)
    if path.exists():
        stored = json.loads(path.read_text())
        changed = [k for k in current if current[k] != stored.get(k)]
        if changed == ["code"] and task.split != "tuning":
            print(f"WARNING: {group_name}: the model code changed since this run was started", flush=True)
        elif changed:
            new_name = "model.batch_id" if task.split == "tuning" else "--run-id"
            raise ValueError(
                f"{group_dir} holds results of other settings, data or code (changed: {', '.join(changed)}). "
                f"Nothing was deleted; use a new {new_name}."
            )
    if not path.exists():
        _write_atomic(path, json.dumps(current, indent=1).encode())


def _zero_shot_dir(task: _Task, group_name: str, pair_ids: list[int]) -> Path | None:
    r"""Find the checkpoint directory of the zero-shot group that matches a few-shot group.

    In order: ``model.zero_shot_checkpoint_dir``; the same run; for tuning
    and profiling, the best tuning trial of the zero-shot group (see
    `tuned_config_path`).
    """
    if group_name.startswith("zs_"):
        return None
    if task.fit_each_pair and not getattr(task.model_class, "needs_zero_shot_checkpoint", False):
        return None
    explicit = task.model_config.get("zero_shot_checkpoint_dir")
    if explicit is not None:
        path = Path(explicit)
        if not path.is_absolute():
            path = top_dir / path
        if not path.is_dir():
            raise FileNotFoundError(f"model.zero_shot_checkpoint_dir does not exist: {path}")
        return path
    if task.fit_each_pair:
        twin = _zero_shot_twin(task.dataset_config, task.dataset_name, pair_ids[0])
        pair = _get_windowed_pair(task.dataset_config, task.dataset_name, twin)
        zero_shot = _group_name(pair, fit_each_pair=True)
    else:
        zero_shot = "zs_" + group_name.rsplit("_", 1)[1]
    path = task.root / zero_shot / "checkpoint"
    if (path.parent / "fit.json").exists():
        return path
    if task.split == "tuning":
        tuned = tuned_config_path(task.dataset_name, task.model_config["name"], zero_shot)
        if tuned.exists():
            batch_id = yaml.safe_load(tuned.read_text())["tuning"]["batch_id"]
            path = _model_root(task.config) / "validation" / str(batch_id) / zero_shot / "checkpoint"
            if (path.parent / "fit.json").exists():
                return path
    return None


def tuned_config_path(dataset_name: str, model_name: str, group_name: str) -> Path:
    r"""Return where the tuning pipeline stores the best configuration of a model and fit group."""
    return top_dir / "results" / dataset_name / model_name / "tuned" / f"{group_name}.yaml"


# ---------------------------------------------------------------------------
# Fit, predict, score
# ---------------------------------------------------------------------------
def _chunks(n: int, size: int) -> list[tuple[int, int]]:
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def _call_groups(model_class: type, eval_sets: list[_EvalSet]) -> list[list[_EvalSet]]:
    r"""Sort evaluation sets into those forecast by one call of ``predict``.

    Each set has its own call, unless the model class sets
    ``shares_context = True``: then sets with identical lookback windows
    (exact and noisy weather of the same buildings) share one.
    """
    if not getattr(model_class, "shares_context", False):
        return [[eval_set] for eval_set in eval_sets]
    by_context: dict[str, list[_EvalSet]] = {}
    for eval_set in eval_sets:
        by_context.setdefault(eval_set.context, []).append(eval_set)
    return list(by_context.values())


def _predict_chunk(
    model: Any, eval_sets: list[_EvalSet], params: dict[str, int], windows, buildings
) -> list[np.ndarray]:
    r"""Forecast one chunk of windows and buildings for evaluation sets with the same context; check the shapes.

    The model gets read-only copies, so a chunk is contiguous in memory. With
    one evaluation set, ``predict`` takes and returns single arrays; with
    several (see `_call_groups`), it takes a list of covariates and returns a
    list of forecasts in the same order.
    """
    (w0, w1), (b0, b1) = windows, buildings
    series = eval_sets[0].series[:, b0:b1]
    lookback = _forecast_windows(series, **params, part="lookback")[w0:w1].copy()
    lookback.flags.writeable = False
    all_covariates: list[np.ndarray | None] = []
    for eval_set in eval_sets:
        covariates = None
        if eval_set.covariates is not None:
            covariates = _forecast_windows(eval_set.covariates[:, b0:b1], **params, part="horizon")[w0:w1].copy()
            covariates.flags.writeable = False
        all_covariates.append(covariates)
    keywords = {}
    if getattr(type(model), "needs_starts", False):
        rows = _window_starts(series.shape[0], **params)[w0:w1] + params["lookback"]
        keywords["starts"] = rows + eval_sets[0].first_step
    shared = len(eval_sets) > 1
    result = model.predict(lookback, all_covariates if shared else all_covariates[0], np.arange(b0, b1), **keywords)
    if shared and not (isinstance(result, (list, tuple)) and len(result) == len(eval_sets)):
        raise ValueError(f"{type(model).__name__}.predict must return a list of {len(eval_sets)} forecasts")
    predictions = [np.asarray(p) for p in (result if shared else [result])]
    expected = (w1 - w0, params["horizon"], b1 - b0)
    for prediction in predictions:
        if prediction.shape != expected:
            raise ValueError(f"{type(model).__name__}.predict returned shape {prediction.shape}, expected {expected}")
    return [prediction.astype(np.float32, copy=False) for prediction in predictions]


# File names made by _chunk_path
_CHUNK_NAME = re.compile(r"w\d+-\d+_b\d+-\d+\.npy")


def _chunk_path(shard_dir: Path, eval_set: _EvalSet, windows, buildings) -> Path:
    name = f"w{windows[0]:06d}-{windows[1]:06d}_b{buildings[0]:04d}-{buildings[1]:04d}.npy"
    return shard_dir / "predictions" / eval_set.key / name


def _chunk_grid(task: _Task, eval_set: _EvalSet, params: dict[str, int]) -> tuple[list, list]:
    r"""Return the window ranges and the building ranges into which an evaluation set is divided."""
    n_windows = len(_window_starts(eval_set.series.shape[0], **params))
    if n_windows == 0:
        raise ValueError(f"The {task.split} series {eval_set.key} is shorter than lookback + horizon")
    window_size = _positive_int(task.model_config, "predict_windows", DEFAULT_PREDICT_WINDOWS)
    building_size = _positive_int(task.model_config, "predict_buildings", DEFAULT_PREDICT_BUILDINGS)
    return _chunks(n_windows, window_size), _chunks(eval_set.series.shape[1], building_size)


def _score_set(
    task: _Task, eval_set: _EvalSet, params: dict[str, int], shard_dir: Path, keep_every: int = 1
) -> dict[str, np.ndarray]:
    r"""Sum the errors of all chunks of an evaluation set, per building of the shard.

    With ``keep_every=k`` only every k-th window counts, for the model and for
    persistence alike. These are the windows of a k times larger stride. One
    chunk is in memory at a time.
    """
    window_chunks, building_chunks = _chunk_grid(task, eval_set, params)
    target = eval_set.series[:, :, task.dataset_config["evaluation_params"]["target_channel"]]
    parts = []
    for buildings in building_chunks:
        columns = target[:, slice(*buildings)]
        truth = _forecast_windows(columns, **params, part="horizon")
        last = _forecast_windows(columns, **params, part="lookback")[:, -1]
        total: dict[str, np.ndarray] | None = None
        for windows in window_chunks:
            # First window of this chunk whose index is a multiple of keep_every
            first = windows[0] + (-windows[0]) % keep_every
            if first >= windows[1]:
                continue
            kept = slice(first, windows[1], keep_every)
            saved = np.load(_chunk_path(shard_dir, eval_set, windows, buildings), mmap_mode="r")
            prediction = np.array(saved[first - windows[0] :: keep_every])
            sums = windowed_error_sums(truth[kept], prediction, last[kept])
            sums["nonfinite"] = (~np.isfinite(prediction)).sum(axis=(0, 1))
            total = sums if total is None else {k: total[k] + sums[k] for k in total}
        assert total is not None
        parts.append(total)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _metrics(sums: dict[str, np.ndarray], metrics: list[str]) -> dict[str, float]:
    r"""Turn error sums into scores, clipped as in `ctf4science.eval_module.evaluate_custom`."""
    if sums["nonfinite"].any():
        print(f"WARNING: {sums['nonfinite'].sum()} predicted values are NaN or inf; scoring every metric as the worst")
        return dict.fromkeys(metrics, float(LOWER_IS_BETTER_NONFINITE_SCORE))
    scores = scores_from_error_sums(sums, metrics)
    return {k: float(np.clip(v, LOWER_IS_BETTER_SCORE_MIN, LOWER_IS_BETTER_SCORE_MAX)) for k, v in scores.items()}


def _run_group(task: _Task, name: str, pair_ids: list[int], stage: str = "all") -> None:
    r"""Fit a group and predict and score one shard of its buildings, skipping whatever is already on disk."""
    index, count = task.shard
    group_dir = task.root / name
    _check_fingerprint(task, group_dir, name)
    shard_dir = group_dir / f"shard_{index}of{count}"
    if task.fit_each_pair and task.split == "tuning" and (shard_dir / f"errors_pair{pair_ids[0]}.npz").is_file():
        # The completed trial may have deleted its predictions, but its error sums still suffice for scoring.
        return
    few_shot = name.startswith("fs_")
    # All shards of a zero-shot group share one model; a few-shot model is fitted to the shard's own targets
    checkpoint_dir = (shard_dir if few_shot and count > 1 else group_dir) / "checkpoint"
    fit_record = checkpoint_dir.parent / "fit.json"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if stage == "predict" and not fit_record.exists():
        raise RuntimeError(f"{name}: --stage predict needs a finished fit, but {fit_record} does not exist")
    if stage == "fit" and fit_record.exists():
        print(f"{name}: already fitted")
        return

    train_data, eval_sets = _load_group_data(task, pair_ids, need_eval=stage != "fit")
    first = _get_windowed_pair(task.dataset_config, task.dataset_name, pair_ids[0])
    params = _window_params(task.dataset_config, first, task.stride)
    group = FitGroup(
        name=name,
        pair_ids=list(pair_ids),
        horizon=params["horizon"],
        few_shot=few_shot,
        excitation=_excitation(first),
        checkpoint_dir=checkpoint_dir,
        zero_shot_dir=_zero_shot_dir(task, name, pair_ids),
    )

    grids = {eval_set.key: _chunk_grid(task, eval_set, params) for eval_set in eval_sets}

    work = []  # calls of predict: (evaluation sets whose chunk is missing, windows, buildings)
    for sets in _call_groups(task.model_class, eval_sets):
        window_chunks, building_chunks = grids[sets[0].key]
        for buildings in building_chunks:
            for windows in window_chunks:
                missing = [s for s in sets if not _chunk_path(shard_dir, s, windows, buildings).exists()]
                if missing:
                    work.append((missing, windows, buildings))

    total = sum(len(w) * len(b) for w, b in grids.values())
    if total:
        done = total - sum(len(sets) for sets, _, _ in work)
        print(f"{name} shard {index}/{count}: {done} of {total} chunks already done", flush=True)
    if work or stage == "fit":
        model = task.model_class(copy.deepcopy(task.config), group)
        # A tuning trial projects from this number how long its validation will take
        trial_control.current().n_forecasts = sum((w[1] - w[0]) * (b[1] - b[0]) * len(sets) for sets, w, b in work)
        start = time.perf_counter()
        model.fit(train_data)
        seconds = time.perf_counter() - start
        print(f"{name}: fit took {seconds:.1f} s", flush=True)
        if not fit_record.exists():
            _write_atomic(fit_record, json.dumps({"seconds": seconds}).encode())
        del train_data
        start = time.perf_counter()
        for i, (sets, windows, buildings) in enumerate(work, 1):
            for eval_set, prediction in zip(sets, _predict_chunk(model, sets, params, windows, buildings)):
                buffer = io.BytesIO()
                np.save(buffer, prediction)
                _write_atomic(_chunk_path(shard_dir, eval_set, windows, buildings), buffer.getvalue())
            if i == len(work) or i % max(1, len(work) // 10) == 0:
                print(f"{name}: {i}/{len(work)} calls of predict in {time.perf_counter() - start:.1f} s", flush=True)

    for eval_set in eval_sets:
        sums = _score_set(task, eval_set, params, shard_dir)
        sums["building_id"] = np.array(eval_set.building_ids)
        for pair_id in eval_set.pair_ids:
            _write_arrays(shard_dir / f"errors_pair{pair_id}.npz", **sums)


def _merge_group(task: _Task, name: str, pair_ids: list[int], count: int) -> dict[int, dict[str, float]]:
    r"""Combine the error sums of all shards of a group into the scores of its pairs."""
    group_dir = task.root / name
    results = {}
    for pair_id in pair_ids:
        paths = [group_dir / f"shard_{i}of{count}" / f"errors_pair{pair_id}.npz" for i in range(count)]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{name}: {len(missing)} of {count} shards are not finished, e.g. {missing[0]}")
        if task.fit_each_pair:
            _check_fingerprint(task, group_dir, name)
        shards = []
        for path in paths:
            with np.load(path) as f:
                shards.append({k: f[k] for k in f.files})
        sums = {k: np.concatenate([s[k] for s in shards]) for k in shards[0]}
        pair = _get_windowed_pair(task.dataset_config, task.dataset_name, pair_id)
        results[pair_id] = _metrics(sums, pair["metrics"])
        _write_arrays(group_dir / f"errors_pair{pair_id}.npz", **sums)
    return results


def _plan(task: _Task, pair_ids: list[int]) -> tuple[list[tuple[str, list[int]]], dict[int, int]]:
    r"""Return the fit groups to run and, for every requested pair, the pair whose scores it takes.

    A model with ``setting_independent = True`` forecasts few-shot pairs
    exactly as zero-shot ones, so those take the scores of their zero-shot twin.
    """
    if task.fit_each_pair:
        combined_groups = {_group_name(pair) for pair in task.dataset_config["pairs"] if "horizon" in pair}
        if any((task.root / group / "fingerprint.json").is_file() for group in combined_groups):
            new_name = "model.batch_id" if task.split == "tuning" else "--run-id"
            raise ValueError(f"{task.root} contains earlier combined fits. Use a new {new_name} for per-pair fits.")
        source = {p: p for p in pair_ids}
    elif getattr(task.model_class, "setting_independent", False):
        source = {p: _zero_shot_twin(task.dataset_config, task.dataset_name, p) for p in pair_ids}
    else:
        source = {p: p for p in pair_ids}
    return group_pairs(task.dataset_name, sorted(set(source.values())), fit_each_pair=task.fit_each_pair), source


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def _test_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit a model and evaluate it on a windowed dataset")
    parser.add_argument("config", nargs="?", help="model config (already read by the calling script)")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--allow-test", action="store_true", help="allow reading the private test year")
    parser.add_argument("--subset", action="store_true", help="tuning subset of buildings (validation split only)")
    parser.add_argument("--run-id", help="name of the run directory (default: the split)")
    parser.add_argument("--stage", choices=["all", "fit", "predict"], default="all")
    parser.add_argument("--shard", type=_parse_shard, default=(0, 1), metavar="I/N", help="run building shard I of N")
    parser.add_argument("--merge", type=int, metavar="N", help="only combine the results of N finished shards")
    return parser


def run_test(config_path: str | Path, ModelClass: type, argv: Sequence[str] | None = None) -> Path:
    r"""Train on the full training data and evaluate on the test year.

    Results go to ``results/{dataset}/{model}/{run_id}/``: per pair
    ``pair{id}/evaluation_results.yaml``, ``config.yaml`` and
    ``per_building.csv``; per fit group the checkpoint and the predictions.
    A run that is started again with the same run ID continues.

    The windows have the dataset's stride, or ``model.test_stride`` if the
    config sets it (a multiple of the dataset's stride), on both splits.

    Parameters
    ----------
    config_path : str or Path
        Model config with ``dataset`` and ``model`` sections.
    ModelClass : type
        Model class (see the module description).
    argv : sequence of str, optional
        Options (see `_test_parser`). By default they are read from the
        command line of the model's ``run.py``.

    Returns
    -------
    Path
        The run directory.

    Raises
    ------
    PermissionError
        If the test split is requested without ``--allow-test``.
    """
    args = _test_parser().parse_args(_argv(argv))
    if args.split == "test" and not args.allow_test:
        raise PermissionError("Refusing to read the test year without --allow-test (or use --split validation)")
    if args.subset and args.split == "test":
        raise ValueError("--subset is only available with --split validation")
    config = _load_run_config(config_path)
    dataset_name = config["dataset"]["name"]
    dataset_config = get_config(dataset_name)
    root = _model_root(config) / _folder_name(args.run_id or args.split, "--run-id")
    task = _Task(
        config=config,
        dataset_config=dataset_config,
        dataset_name=dataset_name,
        model_class=ModelClass,
        split=args.split,
        root=root,
        stride=_full_run_stride(config, dataset_config),
        subset=args.subset,
        shard=args.shard,
    )
    groups, source = _plan(task, parse_pair_ids(config["dataset"]))
    if args.merge is None:
        for name, pair_ids in groups:
            _run_group(task, name, pair_ids, args.stage)
        if args.stage == "fit" or args.shard[1] > 1:
            return root
    results: dict[int, dict[str, float]] = {}
    group_of = {}
    for name, pair_ids in groups:
        results |= _merge_group(task, name, pair_ids, args.merge or 1)
        group_of |= dict.fromkeys(pair_ids, name)
    for pair_id, from_pair in source.items():
        _save_pair(task, pair_id, from_pair, group_of[from_pair], results[from_pair], args.merge or 1)
    return root


def _per_building_csv(sums: dict[str, np.ndarray]) -> bytes:
    r"""Return the MAE and RMSE of every building, and the MAE of persistence, as a CSV file."""
    mae = sums["abs_error"] / sums["count"]
    rmse = np.sqrt(sums["squared_error"] / sums["count"])
    persistence = sums["persistence_abs_error"] / sums["count"]
    lines = ["building_id,mae,rmse,persistence_mae"]
    lines += [f"{b},{m:.8g},{r:.8g},{p:.8g}" for b, m, r, p in zip(sums["building_id"], mae, rmse, persistence)]
    return ("\n".join(lines) + "\n").encode()


def _save_pair(
    task: _Task, pair_id: int, from_pair: int, group_name: str, scores: dict[str, float], n_shards: int
) -> None:
    r"""Write the scores of one pair, overall and per building."""
    pair_dir = task.root / f"pair{pair_id}"
    config = copy.deepcopy(task.config)
    config["run"] = {
        "split": task.split,
        "stride": task.stride,
        "subset": task.subset,
        "group": group_name,
        "shards": n_shards,
    }
    if from_pair != pair_id:
        config["run"]["scores_copied_from_pair"] = from_pair
    _write_yaml(pair_dir / "config.yaml", config)
    _write_yaml(pair_dir / "evaluation_results.yaml", scores)
    with np.load(task.root / group_name / f"errors_pair{from_pair}.npz") as sums:
        _write_atomic(pair_dir / "per_building.csv", _per_building_csv(sums))
    print(f"pair {pair_id}: " + ", ".join(f"{k}={v:.6g}" for k, v in scores.items()), flush=True)


def run_validation(config_path: str | Path, ModelClass: type) -> dict[str, Any]:
    r"""Run one tuning trial: train and evaluate on the tuning split, never on the test year.

    Writes ``results_{batch_id}.yaml`` next to the script that calls this
    function (the model's ``run_opt.py``), where the tuner looks for it.
    The checkpoint stays in
    ``results/{dataset}/{model}/validation/{batch_id}/{group}/checkpoint``.

    Model settings read here: ``batch_id`` (default ``manual``),
    ``tuning_subset`` (default true), ``validation_stride`` (default 25),
    ``n_val_rows`` (default 2688) and, without the tuning subset,
    ``n_holdout`` (default 45) and ``validation_seed`` (default 0).

    Parameters
    ----------
    config_path : str or Path
        Model config with ``dataset`` and ``model`` sections.
    ModelClass : type
        Model class (see the module description).

    Returns
    -------
    dict
        The content of the results file.
    """
    caller_dir = Path(sys._getframe(1).f_code.co_filename).resolve().parent
    config = _load_run_config(config_path)
    batch_id = _folder_name(config["model"].get("batch_id", "manual"), "model.batch_id")
    task = _tuning_task(config, ModelClass, _model_root(config) / "validation" / batch_id)
    pair_ids = parse_pair_ids(config["dataset"])
    groups, source = _plan(task, pair_ids)
    results: dict[int, dict[str, float]] = {}
    for name, group_pair_ids in groups:
        _run_group(task, name, group_pair_ids)
        results |= _merge_group(task, name, group_pair_ids, 1)
    content = {
        "batch_id": f"hyper_opt_{batch_id}",
        "model": config["model"]["name"],
        "dataset": config["dataset"]["name"],
        "pairs": [{"pair_id": p, "metrics": results[source[p]]} for p in pair_ids],
    }
    _write_yaml(caller_dir / f"results_{batch_id}.yaml", content)
    for name, _ in groups:
        _delete_trial_predictions(task, name)
    return content


def _delete_trial_predictions(task: _Task, group_name: str) -> None:
    r"""Delete the saved predictions of a finished tuning trial; its scores and checkpoint stay.

    Only the prediction files written by `_run_group` are deleted, one by one,
    and only if they really lie in the trial's own folder below
    ``validation/``. Folders go only when empty.
    """
    if task.split != "tuning":
        raise ValueError(f"Only tuning trials have temporary predictions, not the {task.split} split")
    trial_dir = _model_root(task.config).resolve() / "validation" / task.root.name
    predictions_dir = task.root / group_name / "shard_0of1" / "predictions"
    if predictions_dir.resolve() != trial_dir / group_name / "shard_0of1" / "predictions":
        raise ValueError(f"{predictions_dir} is not in the folder of its tuning trial, {trial_dir}")
    for set_dir in predictions_dir.iterdir():
        if set_dir.is_symlink() or not set_dir.is_dir():
            continue
        for path in set_dir.iterdir():
            if _CHUNK_NAME.fullmatch(path.name):
                path.unlink()
        # A folder that still holds something else is left alone
        with contextlib.suppress(OSError):
            set_dir.rmdir()


# Files with model weights or training state, as written by `ctf4science.windowed_training`, finished or not
_WEIGHTS_NAME = re.compile(r"(pretrained|pretrain_state|finetuned|finetune_state)(_part\d+of\d+)?\.pt(\.tmp\d+)?")


def delete_trial_weights(dataset_name: str, model_name: str, batch_id: str) -> None:
    r"""Delete the model weights of one tuning trial; its scores, settings and logs stay.

    Only files with the names of `ctf4science.windowed_training` in the
    trial's own ``checkpoint`` folders are deleted, one by one. A trial without
    a folder has nothing to delete.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset.
    model_name : str
        ``model.name`` of the trial's config.
    batch_id : str
        ``model.batch_id`` of the trial's config.

    Raises
    ------
    ValueError
        If a folder of the trial really lies somewhere else.
    """
    root = _model_root({"dataset": {"name": dataset_name}, "model": {"name": model_name}})
    trial_dir = root.resolve() / "validation" / _folder_name(batch_id, "model.batch_id")
    if not trial_dir.is_dir():
        return
    for group_dir in trial_dir.iterdir():
        checkpoint_dir = group_dir / "checkpoint"
        if not checkpoint_dir.is_dir():
            continue
        if checkpoint_dir.resolve() != checkpoint_dir:
            raise ValueError(f"{checkpoint_dir} is not in the folder of its tuning trial, {trial_dir}")
        for path in checkpoint_dir.iterdir():
            if _WEIGHTS_NAME.fullmatch(path.name) and path.is_file() and not path.is_symlink():
                path.unlink()


def _tuning_task(config: dict[str, Any], model_class: type, root: Path) -> _Task:
    dataset_name = config["dataset"]["name"]
    return _Task(
        config=config,
        dataset_config=get_config(dataset_name),
        dataset_name=dataset_name,
        model_class=model_class,
        split="tuning",
        root=root,
        stride=_positive_int(config["model"], "validation_stride", DEFAULT_VALIDATION_STRIDE),
        subset=bool(config["model"].get("tuning_subset", True)),
    )


def _profile_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Time fit and predict on a slice of the tuning split")
    parser.add_argument("config", nargs="?", help="model config (already read by the calling script)")
    parser.add_argument("--sources", type=int, default=12, help="source columns to train on (0: all of the split)")
    parser.add_argument("--buildings", type=int, default=4, help="buildings to forecast (0: all of the split)")
    parser.add_argument("--windows", type=int, default=64, help="windows to forecast per building (0: all)")
    parser.add_argument("--output", help="JSON file (default: results/{dataset}/{model}/profile/{group}.json)")
    return parser


def run_profile(config_path: str | Path, ModelClass: type, argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    r"""Time ``fit`` and ``predict`` on a small slice of the tuning split and write one JSON file per fit group.

    ``predict`` is timed on its second call, so one-off setup (compilation,
    weights) is reported separately. The JSON also holds linear estimates of
    the prediction time of the full test year at several strides, and the
    largest difference between predicting all windows at once and in two
    halves (it should be about 0).

    Parameters
    ----------
    config_path : str or Path
        Model config with ``dataset`` and ``model`` sections.
    ModelClass : type
        Model class (see the module description).
    argv : sequence of str, optional
        Options (see `_profile_parser`). By default they are read from the
        command line of the model's ``run_profile.py``.

    Returns
    -------
    list of dict
        The content of the JSON files.
    """
    args = _profile_parser().parse_args(_argv(argv))
    config = _load_run_config(config_path)
    reports = []
    with tempfile.TemporaryDirectory(prefix="ctf_profile_") as scratch:
        task = _tuning_task(config, ModelClass, Path(scratch))
        task.max_buildings = args.buildings or None
        groups, _ = _plan(task, parse_pair_ids(config["dataset"]))
        for name, pair_ids in groups:
            report = _profile_group(task, name, pair_ids, args.sources, args.windows)
            path = Path(args.output) if args.output else _model_root(config) / "profile" / f"{name}.json"
            if args.output and len(groups) > 1:
                path = path.with_name(f"{path.stem}_{name}{path.suffix}")
            _write_atomic(path, json.dumps(report, indent=2).encode())
            print(json.dumps(report, indent=2))
            print(f"Wrote {path}", flush=True)
            reports.append(report)
        if task.fit_each_pair and args.output and len(reports) > 1:
            # Slurm publishes the explicit output path for its whole submission bundle.
            estimates = {
                stride: sum(report["estimated_test_predict_seconds"][stride] for report in reports)
                for stride in reports[0]["estimated_test_predict_seconds"]
            }
            summary = {
                "model": task.model_config["name"],
                "fit_seconds": sum(report["fit_seconds"] for report in reports),
                "test_stride": reports[0]["test_stride"],
                "estimated_test_predict_seconds": estimates,
                "reports": reports,
            }
            _write_atomic(Path(args.output), json.dumps(summary, indent=2).encode())
            print(f"Wrote {args.output}", flush=True)
    return reports


def _profile_group(task: _Task, name: str, pair_ids: list[int], n_sources: int, n_windows: int) -> dict[str, Any]:
    first = _get_windowed_pair(task.dataset_config, task.dataset_name, pair_ids[0])
    params = _window_params(task.dataset_config, first, task.stride)
    task.max_rows = params["lookback"] + params["horizon"] + (n_windows - 1) * params["stride"] if n_windows else None
    start = time.perf_counter()
    train_data, eval_sets = _load_group_data(task, pair_ids)
    load_seconds = time.perf_counter() - start
    # A few-shot fit that loads a source checkpoint still needs its complete source signature.
    loads_source = name.startswith("fs_") and getattr(task.model_class, "needs_zero_shot_checkpoint", False)
    if n_sources and not loads_source:
        train_data[0] = train_data[0][:, :n_sources]
    checkpoint_dir = task.root / name / "checkpoint"
    checkpoint_dir.mkdir(parents=True)
    group = FitGroup(
        name=name,
        pair_ids=list(pair_ids),
        horizon=params["horizon"],
        few_shot=name.startswith("fs_"),
        excitation=_excitation(first),
        checkpoint_dir=checkpoint_dir,
        zero_shot_dir=_zero_shot_dir(task, name, pair_ids),
    )
    model = task.model_class(copy.deepcopy(task.config), group)
    start = time.perf_counter()
    model.fit(train_data)
    fit_seconds = time.perf_counter() - start

    sets = _call_groups(task.model_class, eval_sets)[-1]
    eval_set = sets[-1]
    windows = len(_window_starts(eval_set.series.shape[0], **params))
    buildings = eval_set.series.shape[1]
    # The chunk a real run would use, limited to the slice
    w = min(windows, _positive_int(task.model_config, "predict_windows", DEFAULT_PREDICT_WINDOWS))
    b = min(buildings, _positive_int(task.model_config, "predict_buildings", DEFAULT_PREDICT_BUILDINGS))
    seconds = []
    for _ in range(2):
        start = time.perf_counter()
        whole = np.stack(_predict_chunk(model, sets, params, (0, w), (0, b)))
        seconds.append(time.perf_counter() - start)
    difference = None
    if w > 1:
        parts = ((0, w // 2), (w // 2, w))
        halves = [np.stack(_predict_chunk(model, sets, params, part, (0, b))) for part in parts]
        difference = float(np.abs(np.concatenate(halves, axis=1) - whole).max())

    # Cost of the full test year, assuming time proportional to windows x buildings
    pairs = [_get_windowed_pair(task.dataset_config, task.dataset_name, p) for p in pair_ids]
    shapes = task.dataset_config["metadata"]["matrix_shapes"]
    test_stride = _full_run_stride(task.config, task.dataset_config)
    estimates = {}
    for stride in sorted({test_stride, *PROFILE_STRIDES}):
        n = sum(
            len(_window_starts(shapes[p["test"]][0], params["lookback"], params["horizon"], stride))
            * shapes[p["test"]][1]
            for p in pairs
        )
        estimates[f"stride_{stride}"] = seconds[1] * n / (w * b * len(sets))
    report = {
        "model": task.model_config["name"],
        "group": name,
        "pair_ids": list(pair_ids),
        "train_shapes": [list(a.shape) for a in train_data],
        "load_seconds": load_seconds,
        "fit_seconds": fit_seconds,
        "predict_windows": w,
        "predict_buildings": b,
        "predict_covariate_sets": len(sets),
        "predict_seconds_first_call": seconds[0],
        "predict_seconds": seconds[1],
        "seconds_per_1000_forecasts": 1000 * seconds[1] / (w * b * len(sets)),
        "max_difference_when_rebatched_K": difference,
        "test_stride": test_stride,
        "estimated_test_predict_seconds": estimates,
        "peak_memory_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "cpus": int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        "node": os.environ.get("SLURMD_NODENAME"),
    }
    torch = sys.modules.get("torch")
    if torch is not None:
        with contextlib.suppress(Exception):
            if torch.cuda.is_available():
                report["gpu"] = torch.cuda.get_device_name(0)
                report["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return report
