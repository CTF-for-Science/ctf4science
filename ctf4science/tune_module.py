r"""Tune module for CTF models, orchestrates hyperparameter tuning using Ray Tune.

Supports a single config
file or automatic discovery of configs in a model's
``tuning_config/config_*.yaml``.
"""

import argparse
import collections
import datetime
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ray
import yaml
from ray import tune
from ray.tune import Stopper
from ray.tune.schedulers import ASHAScheduler

from ctf4science.data_module import get_config, is_lower_is_better
from ctf4science.eval_module import SCORE_MIN
from ctf4science.performance_module import PerformanceMonitor
from ctf4science.trial_control import (
    COMPLETED,
    FAILED,
    OUT_OF_TIME,
    OUTCOMES,
    STOPPED_EARLY,
    SearchClock,
    TrialControl,
    TrialStopped,
    activate,
    load_records,
    reports_progress_path,
    save_record,
    write_json,
)
from ctf4science.windowed_runner import delete_trial_weights

top_dir = Path(__file__).parent.parent

# Seconds kept free at the end of a Slurm job for saving results (used with ``drain``)
SAVE_RESERVE_S = 300
# A new trial only starts if this many times the longest trial so far still fits in the budget (used with ``drain``)
DRAIN_SAFETY = 1.2
# Trials that report their progress stop themselves in time, so they start as long as this many seconds are left
MIN_START_S = 120
# Ray ends the experiment this long after the deadline, so that a trial that finishes slightly late still counts.
# It is part of `SAVE_RESERVE_S`.
DRAIN_GRACE_S = 120


def _slurm_allocation() -> dict[str, int] | None:
    r"""Return the CPUs, GPUs and memory (bytes, 0 if unknown) of the current Slurm job, or None outside of one.

    `ray.init` otherwise claims every CPU of the node, which other users share.
    """
    if "SLURM_JOB_ID" not in os.environ:
        return None
    cpus = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE") or "1"
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    gpus = os.environ.get("SLURM_GPUS_ON_NODE")
    memory_mb = int(os.environ.get("SLURM_MEM_PER_NODE") or 0)
    if not memory_mb:
        memory_mb = int(os.environ.get("SLURM_MEM_PER_CPU") or 0) * int(cpus)
    return {
        "cpus": int(cpus),
        "gpus": int(gpus) if gpus is not None and gpus.isdigit() else len(visible),
        "memory": memory_mb * 1024**2,
    }


class _DrainStopper(Stopper):
    r"""Ends the experiment once a trial reports that it was not started for lack of time (see ``drain``)."""

    def __init__(self) -> None:
        self._drained = False

    def __call__(self, trial_id: str, result: dict[str, Any]) -> bool:
        self._drained = self._drained or bool(result.get("trial_skipped"))
        return False

    def stop_all(self) -> bool:
        return self._drained


def _build_parser(description: str) -> argparse.ArgumentParser:
    r"""Build the argument parser of `ModelTuner.run_from_cli`.

    Parameters
    ----------
    description : str
        Description for the argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser for the tuning CLI. ``--mode`` defaults to ``None``, so the
        mode is read from the dataset YAML unless given.
    """
    parser = argparse.ArgumentParser(description=description)

    # Basic arguments
    parser.add_argument("--config-path", help="Path to the model's config file")
    parser.add_argument(
        "--model-name",
        help="Specific model to tune (optional, will be inferred from config file orcurrent directory if not provided)",
    )
    parser.add_argument("--ray-results-dir", help="Directory for Ray temporary results (default: ~/ray_results)")

    # Tuning parameters
    tuning_group = parser.add_argument_group("Tuning Parameters")
    tuning_group.add_argument(
        "--time-budget-hours",
        type=float,
        default=24.0,
        help="Maximum time budget for tuning in hours (default: 24.0)",
    )
    tuning_group.add_argument("--metric", default="score", help="Metric to optimize (default: score)")
    tuning_group.add_argument(
        "--mode",
        choices=["min", "max"],
        default=None,
        help=(
            "Optimization mode: 'min' to minimize or 'max' to maximize the metric "
            "(default: read from the dataset YAML, 'min' if it sets lower_is_better: true, else 'max')"
        ),
    )
    tuning_group.add_argument(
        "--gpus-per-trial",
        type=float,
        default=0,
        help=(
            "Number of GPUs to use per trial (default: 0, meaning use all available GPUs); "
            "a fraction such as 0.5 runs several trials on one GPU"
        ),
    )
    tuning_group.add_argument(
        "--cpus-per-trial",
        type=int,
        help="Number of CPUs (and threads) per trial (default: derived from the available CPUs)",
    )
    tuning_group.add_argument(
        "--run-id",
        help="Name of the output directory instead of a timestamp; a run with the same ID resumes after an interruption",
    )
    tuning_group.add_argument(
        "--drain",
        action="store_true",
        help=(
            "Lose no trial at the end of the time budget: a trial whose model reports its progress stops itself if it "
            "would not finish in time; other models start no trial that would not fit, judged by the longest one so "
            "far. Also keeps the budget within the wall time of the Slurm job"
        ),
    )
    tuning_group.add_argument(
        "--stop-weak-trials",
        action="store_true",
        help="Stop a trial early if its held-out error is not among the best third (successive halving); needs --drain",
    )
    tuning_group.add_argument(
        "--keep-best-weights-only",
        action="store_true",
        help="Delete the model weights of this run's trials, except those of the best one so far; needs --drain",
    )
    tuning_group.add_argument(
        "--best-config-path", help="Also write the best config, with its score, to this YAML file"
    )

    # Performance monitoring arguments
    performance_group = parser.add_argument_group("Performance Monitoring (optional)")
    performance_group.add_argument(
        "--enable-performance-monitoring",
        action="store_true",
        help="Enable performance monitoring (average time per run)",
    )
    performance_group.add_argument(
        "--performance-output-dir",
        help="Directory to save performance results (default: results/performance_results)",
    )

    # ASHA scheduler arguments
    asha_group = parser.add_argument_group("ASHA Scheduler (optional)")
    asha_group.add_argument("--use-asha", action="store_true", help="Use ASHA scheduler for early stopping")
    asha_group.add_argument(
        "--asha-max-t", type=int, default=100, help="Maximum number of training iterations for ASHA (default: 100)"
    )
    asha_group.add_argument(
        "--asha-grace-period",
        type=int,
        default=10,
        help="Minimum number of iterations before stopping for ASHA (default: 10)",
    )
    asha_group.add_argument(
        "--asha-reduction-factor",
        type=int,
        default=3,
        help="Factor to reduce the number of trials for ASHA (default: 3)",
    )
    asha_group.add_argument("--asha-brackets", type=int, default=1, help="Number of brackets for ASHA (default: 1)")

    return parser


class ModelTuner:
    r"""Orchestrates hyperparameter tuning for CTF models using Ray Tune.

    Supports tuning with a specific config file or automatically detecting
    all config files in a model's ``tuning_config/config_*.yaml``.

    Parameters
    ----------
    config_path : str
        Path to the configuration file (dataset, model, hyperparameters).
    model_name : str, optional
        Model name; if not provided, inferred from config or directory.
    save_final_config : bool, optional
        Whether to save the final optimal config. Default is ``True``.
    metric : str, optional
        Metric to optimize. Default is ``"score"``.
    mode : str, optional
        Optimization mode ``"min"`` or ``"max"``. Default is ``None``, which
        reads it from the dataset YAML: ``"min"`` if it sets
        ``lower_is_better: true``, otherwise ``"max"``. An explicit value wins.
    ignore_reinit_error : bool, optional
        Whether to ignore Ray reinit errors (dev only). Default is ``False``.
    time_budget_hours : float, optional
        Max time budget in hours. Default is ``24.0``.
    use_asha : bool, optional
        Whether to use ASHA scheduler. Default is ``False``.
    asha_config : dict, optional
        ASHA config (max_t, grace_period, reduction_factor, brackets).
    gpus_per_trial : float, optional
        GPUs per trial (0 = all available). Default is ``0``.
    enable_performance_monitoring : bool, optional
        Enable performance (time) monitoring. Default is ``False``.
    performance_output_dir : str, optional
        Directory for performance results.
    ray_results_dir : str, optional
        Directory for Ray temporary results.
    run_opt_main : callable, optional
        Callable that runs a single optimization trial given a config path
        (typically ``run_opt.main`` from the model directory). Required.

    Raises
    ------
    ValueError
        If config is missing required sections (dataset, model, hyperparameters)
        or if `run_opt_main` is not provided.

    Notes
    -----
    **Class Methods:**

    **run_optimization():**

    - Run the full tuning workflow: create search space, Tuner, fit(), save best config and history when applicable.
    - Returns:
        - None.

    **run_from_cli(description):** (static)

    - Run tuning from the command line: parse CLI, import model-local ``run_opt.main``, run ModelTuner per config.
    - Parameters:
        - description : str, optional. Description for the argument parser. Default ``"CTF Model Hyperparameter Tuner"``.
    - Returns:
        - None.

    **_construct_output_dir():**

    - Construct the output directory path from model, dataset, and pair_id.
      Structure: ``results/tune_results/{model_name}/{dataset_name}/pair_id_{pair_ids}/{timestamp}/``.
    - Returns:
        - Path. Constructed output directory path.

    **_infer_model_name(config_path):** (static)

    - Infer model name from directory structure (e.g. parent of ``tuning_config``).
    - Parameters:
        - config_path : str. Path to the config file.
    - Returns:
        - str. Inferred model name.
    - Raises ``ValueError`` if model name cannot be inferred.

    **_validate_config(self, config):**

    - Validate that the configuration contains required sections: dataset, model, hyperparameters.
    - Parameters:
        - config : dict. Configuration dictionary to validate.
    - Returns:
        - None.
    - Raises ``ValueError`` if required sections are missing or invalid.

    **_validate_param_space(self, param_space):**

    - Validate the parameter space (types, bounds, choices, etc.).
    - Parameters:
        - param_space : dict. Parameter space dictionary to validate.
    - Returns:
        - None.
    - Raises ``ValueError`` if parameter space is empty or invalid.

    **_objective(self, config):**

    - Objective function for Ray Tune: generate config, run model via ``run_opt_main``, sum results.
      Returns ``failure_score`` if the run fails or its results miss a tuned pair, and NaN if the trial was
      stopped early or ran out of time.
    - Parameters:
        - config : dict. Trial hyperparameter configuration.
    - Returns:
        - Dict[str, float]. Dictionary with the optimization metric (e.g. score).

    **_resolve_mode(mode, dataset_config):** (static)

    - Resolve the optimization mode: an explicit ``mode`` wins; ``None`` means ``"min"`` if the
      dataset YAML sets ``lower_is_better: true``, otherwise ``"max"``.
    - Parameters:
        - mode : str or None. Explicit mode (``"min"``/``"max"``) or ``None``.
        - dataset_config : dict. Parsed dataset YAML (from ``get_config``).
    - Returns:
        - str. ``"min"`` or ``"max"``.

    **_parse_pair_ids(dataset_config):** (static)

    - Parse pair_id from dataset config (int, list of int, range string such as ``"1-6"``, or ``'all'``).
    - Parameters:
        - dataset_config : dict. The ``dataset`` section from the config file.
    - Returns:
        - list of int or None. Pair IDs to optimize for, or None for all pairs.
    - Raises ``ValueError`` if pair_id is not int, list of ints, a range string, or ``'all'``.

    **_failure_score(self):**

    - Score given to a failed trial: the worst sum a clipped trial can reach. Counts every default
      metric of each tuned pair, or one metric per pair when the dataset YAML sets ``tuning_metric``.
    - Returns:
        - float. ``SCORE_MIN * n`` for ``mode='max'``, ``-SCORE_MIN * n`` for ``mode='min'``.
    - Raises ``ValueError`` if no tuned pair exists in the dataset, or if a tuned pair does not list
      ``tuning_metric`` among its metrics.

    **_sum_results(self, results):**

    - Sum metric values from the results dictionary (all pairs in ``results['pairs']``). When the dataset
      YAML sets ``tuning_metric``, only that metric is summed.
    - Parameters:
        - results : dict. Evaluation results from run_opt (pairs with metrics).
    - Returns:
        - float. Sum of the metric values.
    - Raises ``ValueError`` if the results do not cover every tuned pair (the trial then gets
      ``failure_score``), so a run that skips a pair cannot get a better sum.

    **_create_search_space(self, tuning_config):**

    - Build a Ray Tune search space dictionary from the tuning config.
    - Parameters:
        - tuning_config : dict. Hyperparameter spec (type, lower_bound, upper_bound, choices, etc.).
    - Returns:
        - dict. Ray Tune search space.
    - Raises ``Exception`` if required keys or types are missing or unsupported.

    **_generate_config(self, config, template, name):**

    - Generate a YAML config file with the given hyperparameters and save to output_dir.
    - Parameters:
        - config : dict. Selected hyperparameters.
        - template : dict. Config template to fill.
        - name : str. Output filename base (without extension).
    - Returns:
        - str. Path to the generated configuration file.

    **_get_resources():**

    - Get resource configuration (cpu, gpu) for Ray Tune trials.
    - Returns:
        - dict. Keys ``cpu`` and ``gpu`` for per-trial resources.
    """

    def __init__(
        self,
        config_path: str,
        model_name: str | None = None,
        save_final_config: bool = True,
        metric: str = "score",
        mode: str | None = None,
        ignore_reinit_error: bool = False,
        time_budget_hours: float = 24.0,  # Default time budget of 24 hours
        use_asha: bool = False,  # Whether to use ASHA scheduler
        asha_config: dict[str, Any] | None = None,  # Configuration for ASHA scheduler
        gpus_per_trial: float = 0,  # Number of GPUs to use per trial (0 means use all available)
        enable_performance_monitoring: bool = False,  # Whether to enable performance monitoring (average time per run)
        performance_output_dir: str | None = None,  # Directory for performance results
        ray_results_dir: str | None = None,  # Directory for Ray temporary results
        run_opt_main: Callable[[str], None] | None = None,
        cpus_per_trial: int | None = None,  # CPUs (and threads) per trial (None: derived from the available CPUs)
        run_id: str | None = None,  # Output directory name; the same ID resumes an interrupted run
        drain: bool = False,  # Lose no trial at the end of the time budget
        best_config_path: str | None = None,  # Extra copy of the best config, with its score
        stop_weak_trials: bool = False,  # Stop trials early whose held-out error is not among the best third
        keep_best_weights_only: bool = False,  # Delete the model weights of all other trials of this run
    ) -> None:
        r"""Initialize the ModelTuner; see class docstring for parameters."""

        if run_opt_main is None:
            raise ValueError(
                "ModelTuner requires a run_opt_main callable that accepts a config path. "
                "Import it from your model's run_opt.py and pass it to ModelTuner."
            )
        self._run_opt_main: Callable[[str], None] = run_opt_main
        # Load and validate configuration
        with open(config_path, "r") as f:
            self.hp_config = yaml.safe_load(f)
        self._validate_config(self.hp_config)

        # Extract parameter space from config
        self.param_space = self.hp_config.get("hyperparameters") or {}
        self._validate_param_space(self.param_space)

        # Determine model_name with fallback hierarchy: provided -> config file -> directory structure
        # First try to get from config file if not explicitly provided
        if not model_name:
            model_name = self.hp_config.get("model", {}).get("name")
        # If still no model_name, infer it from directory structure
        if not model_name:
            model_name = self._infer_model_name(config_path=config_path)

        self.model_name = model_name
        print(f"Model_name: {self.model_name}")

        # Parse and store pair_ids for objective function filtering
        self.pair_ids = self._parse_pair_ids(self.hp_config["dataset"])

        # Dataset YAML: source of the default mode and of tuning_metric
        self.dataset_config = get_config(self.hp_config["dataset"]["name"])
        self.tuning_metric = self.dataset_config.get("tuning_metric")

        self.save_final_config = save_final_config
        self.metric = metric
        self.mode = self._resolve_mode(mode, self.dataset_config)
        print(f"Optimization mode: {self.mode}" + (" (from dataset)" if mode is None else ""))
        if self.tuning_metric is not None:
            print(f"Tuning metric: {self.tuning_metric} (from dataset)")
        self.failure_score = self._failure_score()
        self.ignore_reinit_error = ignore_reinit_error
        self.time_budget_hours = time_budget_hours

        # Inform user if multiple pair_ids are being used
        if self.pair_ids is not None and len(self.pair_ids) > 1:
            print(
                f"Note: Processing {len(self.pair_ids)} pair_ids ({self.pair_ids}). Each trial will take approximately {len(self.pair_ids)}x longer."
            )
        self.use_asha = use_asha
        self.gpus_per_trial = gpus_per_trial
        self.ray_results_dir = ray_results_dir
        self.cpus_per_trial = cpus_per_trial
        self.run_id = run_id
        self.drain = drain
        if (stop_weak_trials or keep_best_weights_only) and not drain:
            raise ValueError("stop_weak_trials and keep_best_weights_only need drain")
        self.stop_weak_trials = stop_weak_trials
        self.keep_best_weights_only = keep_best_weights_only
        self.best_config_path = best_config_path
        self.deadline: float | None = None

        # Initialize output directory
        self.output_dir = self._construct_output_dir()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Performance monitoring setup
        self.enable_performance_monitoring = enable_performance_monitoring
        self.performance_output_dir = performance_output_dir or str(self.output_dir / "performance_results")
        self.performance_monitor = None
        if self.enable_performance_monitoring:
            print(f"Performance monitoring enabled (time only), output directory: {self.performance_output_dir}")

        # Set up optional ASHA configuration
        self.asha_config = asha_config or {
            "max_t": 100,  # Maximum number of training iterations
            "grace_period": 10,  # Minimum number of iterations before stopping
            "reduction_factor": 3,  # Factor to reduce the number of trials
            "brackets": 1,  # Number of brackets for ASHA
        }

        # Initialize Ray if not already initialized
        if not ray.is_initialized():  # pyrefly: ignore
            try:
                ray_init_kwargs: dict[str, Any] = {
                    "ignore_reinit_error": self.ignore_reinit_error,
                    "include_dashboard": False,  # Disable dashboard for local runs
                    "_system_config": {
                        "object_spilling_threshold": 0.8,  # 80% memory threshold
                        "object_store_full_delay_ms": 100,  # Delay when store is full
                    },
                }

                # Add custom results directory if specified
                if self.ray_results_dir:
                    ray_init_kwargs["_temp_dir"] = self.ray_results_dir
                ray_init_kwargs.update(self._slurm_ray_kwargs())

                ray.init(**ray_init_kwargs)
                resources = ray.cluster_resources()  # pyrefly: ignore
                print("Ray initialized successfully with resources:")
                print(f"  - CPUs: {resources.get('CPU', 0)}")
                print(f"  - GPUs: {resources.get('GPU', 0)}")
                if self.ray_results_dir:
                    print(f"  - Ray results directory: {self.ray_results_dir}")
            except Exception as e:
                print(f"Warning: Ray initialization had issues: {e!s}")
                print("Attempting to continue with local execution...")
                ray_init_kwargs = {"ignore_reinit_error": self.ignore_reinit_error, "local_mode": True}
                if self.ray_results_dir:
                    ray_init_kwargs["_temp_dir"] = self.ray_results_dir
                ray_init_kwargs.update(self._slurm_ray_kwargs())
                ray.init(**ray_init_kwargs)

    def _slurm_ray_kwargs(self) -> dict[str, Any]:
        r"""Return the `ray.init` arguments that keep Ray inside the current Slurm job (none outside of one).

        Ray gets the job's CPUs, GPUs and at most 30% of its memory as object
        store, starts its own instance rather than joining one on the same
        node, and keeps its temporary files on the node-local ``$TMPDIR``.
        """
        allocation = _slurm_allocation()
        if allocation is None:
            return {}
        kwargs: dict[str, Any] = {
            "address": "local",
            "num_cpus": allocation["cpus"],
            "num_gpus": allocation["gpus"],
        }
        if allocation["memory"]:
            kwargs["object_store_memory"] = max(100 * 1024**2, int(0.3 * allocation["memory"]))
        # Short name: Ray puts Unix sockets, whose paths are limited to 107 bytes, below this directory
        self.ray_temp_dir = Path(os.environ.get("TMPDIR") or "/tmp") / f"ray{os.environ['SLURM_JOB_ID']}"
        kwargs["_temp_dir"] = str(self.ray_temp_dir)
        if self.cpus_per_trial is not None:
            threads = str(self.cpus_per_trial)
            names = ("SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            kwargs["runtime_env"] = {"env_vars": dict.fromkeys(names, threads)}
        return kwargs

    def _construct_output_dir(self) -> Path:
        r"""Construct the output directory path for tune results.

        Path is built from `model_name`, dataset name, and pair_id. Structure:
        ``results/tune_results/{model_name}/{dataset_name}/pair_id_{pair_ids}/{timestamp}/``.

        Returns
        -------
        Path
            Constructed output directory path.
        """
        # Get model name
        model_name = self.model_name

        # Get dataset name and pair IDs
        dataset_name = self.hp_config["dataset"]["name"]
        pair_ids_str = "_".join(map(str, self.pair_ids)) if self.pair_ids else "all"

        # Create timestamp, unless the run has a fixed name
        timestamp = self.run_id or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        # Construct path
        output_dir = (
            top_dir / "results" / "tune_results" / model_name / dataset_name / f"pair_id_{pair_ids_str}" / timestamp
        )

        return output_dir

    @staticmethod
    def _infer_model_name(config_path: str) -> str:
        r"""Infer model name from directory structure.

        Expects config under a ``tuning_config`` directory; the parent of
        that directory is taken as the model name (e.g. ``models/MyModel/tuning_config/``).

        Parameters
        ----------
        config_path : str
            Path to the config file.

        Returns
        -------
        str
            Inferred model name.

        Raises
        ------
        ValueError
            If model name cannot be inferred from `config_path`.
        """

        # Config files are typically in: models/{model_name}/tuning_config/config_*.yaml
        config_path_obj = Path(config_path)
        parts = config_path_obj.resolve().parts

        try:
            idx = parts.index("tuning_config")
            if idx > 0:
                return parts[idx - 1]
        except ValueError:
            pass

        raise ValueError(
            f"Could not infer model_name from config_path {config_path}. "
            f"Please provide model_name parameter, ensure config file contains model.name, "
            f"or ensure config_path contains 'tuning_config' directory"
        )

    def _validate_config(self, config: dict[str, Any]) -> None:
        r"""Validate that the configuration has required sections.

        Checks for the presence of ``dataset`` and ``model`` in `config`.
        ``hyperparameters`` may be missing or empty: the model then runs as a
        single trial.

        Parameters
        ----------
        config : dict
            Configuration dictionary to validate.

        Raises
        ------
        ValueError
            If any required section is missing.
        """
        required_sections = ["dataset", "model"]
        for section in required_sections:
            if section not in config:
                raise ValueError(f"Missing required section in config: {section}")

    def _validate_param_space(self, param_space: dict[str, Any]) -> None:
        r"""Validate the parameter space configuration.

        Ensures each parameter has a valid ``type`` (e.g. uniform, loguniform,
        choice, grid_search), required bounds or choices, and ``q`` for
        q-prefixed types.

        Parameters
        ----------
        param_space : dict
            Parameter space dictionary to validate.

        Raises
        ------
        ValueError
            If any parameter has invalid type, bounds, or missing keys.
        """
        for param_name, param_config in param_space.items():
            if not isinstance(param_config, dict):
                raise TypeError(f"Parameter {param_name} must be a dictionary")

            param_type = param_config.get("type")
            if not param_type:
                raise ValueError(f"Missing type for parameter {param_name}")

            if param_config["type"] not in [
                "uniform",
                "quniform",
                "loguniform",
                "qloguniform",
                "randn",
                "qrandn",
                "randint",
                "qrandint",
                "lograndint",
                "qlograndint",
                "choice",
                "grid_search",
            ]:
                raise ValueError(f"Invalid type for hyperparameter {param_name}")

            # Validate bounds for numeric parameters
            if param_config["type"] in [
                "uniform",
                "quniform",
                "loguniform",
                "qloguniform",
                "randn",
                "qrandn",
                "randint",
                "qrandint",
                "lograndint",
                "qlograndint",
            ]:
                if "lower_bound" not in param_config or "upper_bound" not in param_config:
                    raise ValueError(f"Missing bounds for hyperparameter {param_name}")
                if param_config["lower_bound"] >= param_config["upper_bound"]:
                    raise ValueError(
                        f"Invalid bounds for hyperparameter {param_name}: lower_bound must be less than upper_bound"
                    )

            # Validate q for q-prefixed parameters
            if param_type.startswith("q") and "q" not in param_config:
                raise ValueError(f"Missing q value for parameter {param_name}")

            # Validate choices for choice type
            if param_config["type"] == "choice" and "choices" not in param_config:
                raise ValueError(f"Missing choices for parameter {param_name}")

            # Validate grid for grid_search type
            if param_config["type"] == "grid_search" and "grid" not in param_config:
                raise ValueError(f"Missing grid values for parameter {param_name}")

    def _objective(self, config: dict[str, Any]) -> dict[str, Any]:
        r"""Objective function for Ray Tune: run one trial and return the metric.

        Called by Ray Tune for each trial. Generates a config with the trial's
        hyperparameters, runs the model via `run_opt_main`, loads results from
        the run's YAML, and returns a dict with the optimization metric (e.g. score).
        On failure, or when the results do not cover every tuned pair, returns
        ``self.failure_score`` (see `_failure_score`).

        Parameters
        ----------
        config : dict
            Trial hyperparameter configuration from Ray Tune.

        Returns
        -------
        dict
            The metric name with the trial's score (float), and
            ``trial_failed: True`` if the score is the failure score. A trial
            that was stopped has the score NaN and its outcome under
            ``trial_stopped``.
        """
        batch_id = self._batch_id(str(tune.get_context().get_trial_id()))
        if not self.drain:
            return self._run_trial(config, batch_id)
        return self._run_trial_in_time(config, batch_id)

    def _run_trial_in_time(self, config: dict[str, Any], batch_id: str) -> dict[str, Any]:
        r"""Run one trial for `_objective`, unless the time left is too short for another one (see ``drain``).

        Every trial runs in its own process. They share what the others need to
        know through files: a marker while a trial runs, a record once it has ended.
        """
        records = {record["batch_id"]: record for record in load_records(self.output_dir)}
        if batch_id in records:
            # It ended just before the search was interrupted, too late for Ray to notice
            result = records[batch_id]["result"]
            if self.keep_best_weights_only:
                self._prune_weights(batch_id, result)
            return result
        start = time.time()
        running_dir = self.output_dir / "running"
        if not self._may_start(start, list(records.values())):
            assert self.deadline is not None
            # Reporting this result ends the experiment, so first let the running trials finish
            while any(running_dir.iterdir()) and time.time() < self.deadline + DRAIN_GRACE_S:
                time.sleep(1)
            return {self.metric: math.nan, "trial_skipped": True}
        marker = running_dir / batch_id
        marker.touch()
        try:
            with activate(TrialControl(self.output_dir, batch_id, self.deadline, self.stop_weak_trials)):
                result = self._run_trial(config, batch_id)
            record = {
                "batch_id": batch_id,
                "outcome": self._outcome(result),
                "seconds": round(time.time() - start, 1),
                "settings": config,
                "result": result,
            }
            save_record(self.output_dir, batch_id, record)
            # While the marker exists, no other trial ends the experiment
            if self.keep_best_weights_only and record["outcome"] is not None:
                self._prune_weights(batch_id, result)
        finally:
            marker.unlink(missing_ok=True)
        return result

    def _batch_id(self, trial_id: str) -> str:
        r"""Return the name of a trial's files, which no other search uses.

        Ray derives trial IDs from the clock, so searches that start together
        can get the same ones. The tuned pairs and a hash of the output
        directory make them unique. Both stay the same when a search resumes.
        """
        pairs = "_".join(map(str, self.pair_ids)) if self.pair_ids else "all"
        search = hashlib.sha1(str(self.output_dir).encode()).hexdigest()[:6]
        return f"{trial_id}_pair{pairs}_{search}"

    def _may_start(self, now: float, records: list[dict[str, Any]]) -> bool:
        r"""Return whether a new trial may start at time `now`, given the records of the trials that have ended."""
        if self.deadline is None or not records:
            return True
        time_left = self.deadline - now
        if reports_progress_path(self.output_dir).exists():
            # Such a trial stops itself if it is too slow. Without time for the fastest one so far, none would finish.
            fastest = min((r["seconds"] for r in records if r["outcome"] == COMPLETED), default=0)
            return time_left >= max(MIN_START_S, fastest)
        return time_left >= DRAIN_SAFETY * max(r["seconds"] for r in records)

    def _outcome(self, result: dict[str, Any]) -> str | None:
        r"""Return one of `OUTCOMES` for the result that a trial reported, or None if it did not run to an end."""
        if result.get("trial_failed"):
            return FAILED
        if "trial_stopped" in result:
            return result["trial_stopped"]
        return COMPLETED if math.isfinite(result.get(self.metric, math.nan)) else None

    def _prune_weights(self, batch_id: str, result: dict[str, Any]) -> None:
        r"""Delete the model weights of an ended trial, or those of the best trial before it if this one is better.

        Scores, settings and logs stay. Trials with exactly the best score all
        keep their weights, because any of them may be selected in the end.
        """
        dataset_name, model_name = self.hp_config["dataset"]["name"], self.hp_config["model"].get("name")
        best_path = self.output_dir / "best_trials.json"
        with open(self.output_dir / "best_trials.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # another trial may end at the same time; released when the file closes
            best = json.loads(best_path.read_text()) if best_path.exists() else None
            kept = best["batch_ids"] if best else []
            obsolete = [] if batch_id in kept else [batch_id]
            if batch_id not in kept and self._outcome(result) == COMPLETED:
                score = result[self.metric]
                if best is None or (score < best["score"] if self.mode == "min" else score > best["score"]):
                    write_json(best_path, {"score": score, "batch_ids": [batch_id]})
                    obsolete = kept
                elif score == best["score"]:
                    write_json(best_path, {"score": score, "batch_ids": [*kept, batch_id]})
                    obsolete = []
            for name in obsolete:
                delete_trial_weights(dataset_name, model_name, name)

    def _ended_trials(self, results: Any) -> list[dict[str, Any]]:
        r"""Return the batch ID, outcome, settings and result of every trial that ran to an end.

        With ``drain`` they come from the records, not from Ray: another trial
        may end the experiment before Ray has received the result of the last
        one. The weights are kept by the records, too (see `_prune_weights`).
        """
        if self.drain:
            return load_records(self.output_dir)
        trials = []
        for ray_result in results:
            result = ray_result.metrics or {}
            batch_id = self._batch_id(str(result.get("trial_id")))
            trials.append(
                {
                    "batch_id": batch_id,
                    "outcome": self._outcome(result),
                    "settings": ray_result.config,
                    "result": result,
                }
            )
        return trials

    def _prune_unfinished_trials(self) -> None:
        r"""Delete the training states of trials that were interrupted and did not run again before the search ended."""
        best_path = self.output_dir / "best_trials.json"
        kept = json.loads(best_path.read_text())["batch_ids"] if best_path.exists() else []
        # A trial deletes its config file when it ends, unless it failed
        for path in self.output_dir.glob(f"hp_config_*{self._batch_id('')}.yaml"):
            batch_id = path.stem.removeprefix("hp_config_")
            if batch_id not in kept:
                delete_trial_weights(self.hp_config["dataset"]["name"], self.hp_config["model"].get("name"), batch_id)

    def _run_trial(self, config: dict[str, Any], batch_id: str) -> dict[str, Any]:
        r"""Run one trial for `_objective`."""
        failure = {self.metric: self.failure_score, "trial_failed": True}
        try:
            # Create a copy of the blank config to avoid modifying the original
            trial_config = self.blank_config.copy()

            # Add batch_id to model config
            trial_config["model"]["batch_id"] = batch_id

            # Create config file
            config_path = self._generate_config(config, trial_config, f"hp_config_{batch_id}")

            # Run model via injected callable
            try:
                self._run_opt_main(config_path)
            except TrialStopped as stopped:
                print(f"Trial {batch_id} {stopped.outcome.replace('_', ' ')}: {stopped}", flush=True)
                Path(config_path).unlink(missing_ok=True)
                # NaN is never selected as the best score
                return {self.metric: math.nan, "trial_stopped": stopped.outcome}
            except Exception as e:
                print(f"Training failed: {e!s}")
                traceback.print_exc()
                # Return a very poor score to indicate failure
                return failure

            # Extract results and clean up files
            # Get the directory where run_opt.py is located
            run_opt_dir = Path(self._run_opt_main.__code__.co_filename).parent
            results_path = run_opt_dir / f"results_{batch_id}.yaml"

            if not results_path.exists():
                print(f"Results file not found: {results_path}")
                return failure

            with open(results_path, "r") as f:
                results = yaml.safe_load(f)
            results_path.unlink(missing_ok=True)
            Path(config_path).unlink(missing_ok=True)

            # Sum results (run_opt.py only evaluates the pair_ids specified in the config)
            score = self._sum_results(results)

        except Exception as e:
            print(f"Error in objective function: {e!s}")
            # Return a very poor score to indicate failure
            return failure

        # Return score with metric name
        return {self.metric: score}

    @staticmethod
    def _resolve_mode(mode: str | None, dataset_config: dict[str, Any]) -> str:
        r"""Resolve the optimization mode.

        An explicit `mode` wins. ``None`` means "read it from the dataset":
        ``"min"`` if the dataset YAML sets ``lower_is_better: true`` (e.g. error
        metrics such as MAE), otherwise ``"max"``.

        Parameters
        ----------
        mode : str or None
            Explicit mode (``"min"`` or ``"max"``), or ``None`` to use the dataset.
        dataset_config : dict
            Parsed dataset YAML (as returned by `get_config`).

        Returns
        -------
        str
            ``"min"`` or ``"max"``.
        """
        if mode is not None:
            return mode
        return "min" if is_lower_is_better(dataset_config) else "max"

    @staticmethod
    def _parse_pair_ids(dataset_config: dict[str, Any]) -> list[int] | None:
        r"""Parse pair_id from the dataset section of the config.

        Accepts a single int, a list of ints, an inclusive range string such as
        ``"1-6"`` (as in `data_module.parse_pair_ids`), or ``'all'``. Returns
        ``None`` for ``'all'`` to mean all pairs.

        Parameters
        ----------
        dataset_config : dict
            The ``dataset`` section from the config file.

        Returns
        -------
        list of int or None
            Pair IDs to optimize for, or ``None`` if all pairs should be used.

        Raises
        ------
        ValueError
            If `pair_id` is not an int, list of ints, a range string, or ``'all'``.
        """
        pair_id_config = dataset_config.get("pair_id", "all")

        if pair_id_config == "all":
            return None
        elif isinstance(pair_id_config, int):
            return [pair_id_config]
        elif isinstance(pair_id_config, str) and "-" in pair_id_config:
            try:
                start, end = map(int, pair_id_config.split("-"))
            except ValueError:
                raise ValueError(f"Invalid range format in pair_id: {pair_id_config}") from None
            return list(range(start, end + 1))
        elif isinstance(pair_id_config, list):
            # Validate that all elements are integers
            if not all(isinstance(item, int) for item in pair_id_config):
                raise ValueError(f"Invalid pair_id: {pair_id_config}. All elements must be integers.")
            return pair_id_config
        else:
            raise ValueError(
                f"Invalid pair_id configuration: {pair_id_config}. "
                "Expected int, list of ints, range string (e.g. '1-6'), or 'all'"
            )

    def _failure_score(self) -> float:
        r"""Return the score given to a trial that fails or produces no results.

        The objective is the sum of the metrics over the tuned pairs (see
        `_sum_results`), and `evaluate_custom` clips each metric to a bounded
        range ([-100, 100], or [0, 100] for ``lower_is_better`` datasets). A
        failed trial therefore scores as if every counted metric got its worst
        value (``SCORE_MIN`` = -100 for ``mode='max'``, +100 for ``mode='min'``),
        which is the worst sum a real trial can reach, so failures rank last
        without using infinities. The metrics counted are each tuned pair's
        default ``metrics`` from the dataset YAML, or one metric per tuned pair
        when the dataset YAML sets ``tuning_metric``.

        Returns
        -------
        float
            ``SCORE_MIN * num_metrics`` for ``mode='max'``, or its negation for
            ``mode='min'``.

        Raises
        ------
        ValueError
            If none of the tuned pair IDs exist in the dataset config, or if
            ``tuning_metric`` is set and a tuned pair does not list it in its
            ``metrics``.
        """
        dataset_name = self.hp_config["dataset"]["name"]
        pairs = self._tuned_pairs()
        if not pairs:
            raise ValueError(f"None of the pair IDs {self.pair_ids} exist in the {dataset_name} config")
        if self.tuning_metric is None:
            num_metrics = sum(len(p["metrics"]) for p in pairs)
        else:
            missing = [p["id"] for p in pairs if self.tuning_metric not in p["metrics"]]
            if missing:
                raise ValueError(
                    f"tuning_metric '{self.tuning_metric}' is not in the metrics of pair(s) {missing} "
                    f"of the {dataset_name} config"
                )
            num_metrics = len(pairs)
        worst = SCORE_MIN * num_metrics
        return worst if self.mode == "max" else -worst

    def _tuned_pairs(self) -> list[dict[str, Any]]:
        r"""Return the dataset config entries of the tuned pairs (all pairs when ``pair_ids`` is None)."""
        return [p for p in self.dataset_config["pairs"] if self.pair_ids is None or p["id"] in self.pair_ids]

    def _sum_results(self, results: dict[str, Any]) -> float:
        r"""Sum metric values from the evaluation results.

        Iterates over ``results['pairs']`` and sums each pair's metric values.
        When the dataset YAML sets ``tuning_metric``, only that metric is
        summed (one value per pair); otherwise every metric is summed.
        run_opt only evaluates the pair_ids in the config, so all entries
        are for the requested pairs.

        The results must cover every tuned pair (matched on each entry's
        ``pair_id``). Otherwise a run that skipped a pair would get a smaller
        sum, which is a better score under ``mode='min'``.

        Parameters
        ----------
        results : dict
            Evaluation results from run_opt (must have a ``pairs`` key with
            list of dicts containing ``pair_id`` and ``metrics``).

        Returns
        -------
        float
            Sum of the metric values across all pairs.

        Raises
        ------
        ValueError
            If the results do not cover every tuned pair. `_objective` then
            returns ``failure_score``.
        KeyError
            If ``tuning_metric`` is set and a pair's results do not contain it.
        """
        returned = {pair_dict.get("pair_id") for pair_dict in results["pairs"]}
        missing = [p["id"] for p in self._tuned_pairs() if p["id"] not in returned]
        if missing:
            raise ValueError(f"Results have no entry for tuned pair(s) {missing}")
        total = 0
        for pair_dict in results["pairs"]:
            metric_dict = pair_dict["metrics"]
            if self.tuning_metric is not None:
                if self.tuning_metric not in metric_dict:
                    raise KeyError(f"tuning_metric '{self.tuning_metric}' missing from results of pair {pair_dict}")
                total += metric_dict[self.tuning_metric]
            else:
                for metric in metric_dict:
                    total += metric_dict[metric]
        return total

    def _create_search_space(self, tuning_config: dict[str, Any]) -> dict[str, Any]:
        r"""Build a Ray Tune search space from the tuning config.

        Maps each parameter in `tuning_config` to a Ray Tune sampler (e.g.
        ``tune.uniform``, ``tune.choice``, ``tune.grid_search``) based on
        ``type`` and optional ``lower_bound``, ``upper_bound``, ``choices``,
        ``grid``, ``q``, etc.

        Parameters
        ----------
        tuning_config : dict
            Hyperparameter spec keyed by parameter name. Each value is a dict
            with at least ``type``; numeric types need ``lower_bound`` and
            ``upper_bound``; ``choice`` needs ``choices``; ``grid_search``
            needs ``grid``; q-prefixed types need ``q``.

        Returns
        -------
        dict
            Ray Tune search space (suitable for `param_space`).

        Raises
        ------
        Exception
            If ``type`` is missing, unsupported, or required keys (e.g. bounds,
            choices) are missing for a parameter.
        """
        search_space: dict[str, Any] = {}
        for name, value in tuning_config.items():
            param_dict = value
            if "type" not in param_dict:
                raise KeyError(f"'type' not in {param_dict} keys")

            if param_dict["type"] == "uniform":
                search_space[name] = tune.uniform(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                )
            elif param_dict["type"] == "quniform":
                search_space[name] = tune.quniform(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                    param_dict["q"],
                )
            elif param_dict["type"] == "loguniform":
                search_space[name] = tune.loguniform(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                )
            elif param_dict["type"] == "qloguniform":
                search_space[name] = tune.qloguniform(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                    param_dict["q"],
                )
            elif param_dict["type"] == "randn":
                search_space[name] = tune.randn(param_dict["lower_bound"], param_dict["upper_bound"])
            elif param_dict["type"] == "qrandn":
                search_space[name] = tune.qrandn(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                    param_dict["q"],
                )
            elif param_dict["type"] == "randint":
                search_space[name] = tune.randint(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                )
            elif param_dict["type"] == "qrandint":
                search_space[name] = tune.qrandint(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                    param_dict["q"],
                )
            elif param_dict["type"] == "lograndint":
                search_space[name] = tune.lograndint(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                )
            elif param_dict["type"] == "qlograndint":
                search_space[name] = tune.qlograndint(
                    param_dict["lower_bound"],
                    param_dict["upper_bound"],
                    param_dict["q"],
                )
            elif param_dict["type"] == "choice":
                search_space[name] = tune.choice(param_dict["choices"])
            elif param_dict["type"] == "grid_search":
                search_space[name] = tune.grid_search(param_dict["grid"])
            else:
                raise ValueError(f"Parameter type {param_dict['type']} not supported.")

        return search_space

    def _generate_config(self, config: dict[str, Any], template: dict[str, Any], name: str) -> str:
        r"""Generate a YAML config file with the given hyperparameters.

        Writes `config` into ``template['model']`` and saves the result as
        ``{name}.yaml`` in `output_dir`. Modifies `template` in place.

        Parameters
        ----------
        config : dict
            Selected hyperparameters to write into the template.
        template : dict
            Configuration template; ``template['model']`` is updated with
            keys from `config`.
        name : str
            Output filename without extension (e.g. ``"hp_config_trial_1"``).

        Returns
        -------
        str
            Path to the generated YAML file.
        """
        # Fill out dictionary
        for blank_key, value in config.items():
            template["model"][blank_key] = value
        # Save config
        config_path = self.output_dir / f"{name}.yaml"
        with open(config_path, "w") as f:
            yaml.dump(template, f)
        return str(config_path)

    def _get_resources(self) -> dict[str, Any]:
        r"""Get per-trial resource configuration for Ray Tune.

        Uses Ray cluster resources; reserves 2 CPUs for overhead and divides
        the rest across trials. When GPUs are available, respects
        `gpus_per_trial` (0 means use all GPUs).

        Returns
        -------
        dict
            Keys ``cpu`` and ``gpu``: number of CPUs and GPUs per trial.
        """
        # Let Ray automatically detect available resources
        resources = ray.cluster_resources()  # pyrefly: ignore
        cpu_count = int(resources.get("CPU", 1))
        gpu_count = int(resources.get("GPU", 0))
        if self.cpus_per_trial is not None:
            # Explicit share: Ray runs as many trials at once as fit
            gpus = min(self.gpus_per_trial or gpu_count, gpu_count)
            share = {"cpu": min(self.cpus_per_trial, cpu_count), "gpu": gpus}
            print(f"\nResources: {cpu_count} CPUs and {gpu_count} GPUs, per trial {share}")
            return share

        # Log available resources
        print("\nAvailable resources:")
        print(f"  - CPUs: {cpu_count}")
        print(f"  - GPUs: {gpu_count}")

        # Reserve 2 CPUs for overhead
        reserved_cpus = 2
        available_cpus = max(1, cpu_count - reserved_cpus)

        if gpu_count > 0:
            # If gpus_per_trial is 0, use all available GPUs
            gpus_to_use = gpu_count if self.gpus_per_trial == 0 else min(self.gpus_per_trial, gpu_count)
            # Calculate how many parallel trials we can run
            num_parallel_trials = max(1, int(gpu_count // gpus_to_use))
            cpus_per_trial = max(1, available_cpus // num_parallel_trials)

            # Log resource allocation
            print("\nResource allocation:")
            print(f"  - GPUs per trial: {gpus_to_use}")
            print(f"  - CPUs per trial: {cpus_per_trial}")
            print(f"  - Number of parallel trials: {num_parallel_trials}")

            return {"cpu": cpus_per_trial, "gpu": gpus_to_use}
        else:
            # When no GPUs are available, use a reasonable default number of CPUs per trial
            default_trials = 4  # Default number of parallel trials when no GPUs are available
            cpus_per_trial = max(1, available_cpus // default_trials)

            # Log resource allocation
            print("\nResource allocation (CPU-only):")
            print(f"  - CPUs per trial: {cpus_per_trial}")
            print(f"  - Number of parallel trials: {default_trials}")

            return {"cpu": cpus_per_trial, "gpu": 0}

    def run_optimization(self) -> None:
        r"""Run the complete hyperparameter optimization workflow.

        Creates the search space from config, builds a Ray Tune Tuner with
        optional ASHA scheduler, runs ``tuner.fit()``, and saves the best
        config and tuning history when `save_final_config` is True. Trial
        count is controlled by ``n_trials`` in config and/or `time_budget_hours`;
        tuning stops when either limit is reached. Raises if no trials complete
        or best result cannot be obtained.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If no trials complete successfully or best result/config/metrics
            are unavailable.
        """
        # Initialize performance monitoring if enabled
        if self.enable_performance_monitoring:
            self.performance_monitor = PerformanceMonitor(output_dir=self.performance_output_dir)
            self.performance_monitor.start_monitoring()
        # Create a copy of the configuration to avoid modifying the original
        self.blank_config = self.hp_config.copy()

        # Separate hyperparameters from the main config
        hyperparameters = self.blank_config.pop("hyperparameters", None) or {}
        exhaustive_grid = self.blank_config["model"].pop("exhaustive_grid", False)
        if exhaustive_grid:
            hyperparameters = self._to_grid(hyperparameters)

        # Generate parameter dictionary for Ray Tune
        param_dict = self._create_search_space(hyperparameters)

        # Create Ray Tune object
        trainable = tune.with_resources(self._objective, self._get_resources())

        # Convert time budget from hours to seconds
        time_budget_s = int(self.time_budget_hours * 3600)
        clock = SearchClock(self.output_dir / "search_seconds.json")
        if self.drain:
            if time_budget_s > 0:
                # The jobs of an interrupted search share one time budget
                time_budget_s = max(1, time_budget_s - int(clock.earlier))
            time_budget_s = self._start_drain(time_budget_s)

        # Configure scheduler if ASHA is enabled
        scheduler = None
        if self.use_asha:
            print("\nUsing ASHA scheduler for early stopping with configuration:")
            for key, value in self.asha_config.items():
                print(f"- {key}: {value}")
            print()
            scheduler = ASHAScheduler(
                max_t=self.asha_config["max_t"],
                grace_period=self.asha_config["grace_period"],
                reduction_factor=self.asha_config["reduction_factor"],
                brackets=self.asha_config["brackets"],
            )

        # Create tune config
        tune_config = tune.TuneConfig(metric=self.metric, mode=self.mode, scheduler=scheduler)

        # Get n_trials from config if present
        n_trials = self.blank_config["model"].get("n_trials")
        if not hyperparameters:
            tune_config.num_samples = 1
            print("\nNo hyperparameters: running a single trial")
        elif exhaustive_grid:
            # One sample of a pure grid covers every combination once
            tune_config.num_samples = 1
            size = math.prod(len(value["grid"]) for value in hyperparameters.values())
            print(f"\nExhaustive grid: {size} trials")
        elif n_trials is not None:
            tune_config.num_samples = n_trials
            print(f"\nUsing n_trials from config: {n_trials}")
        else:
            # If no n_trials specified, set a very large number so time budget controls stopping
            tune_config.num_samples = 100000

        # Always set time budget
        if time_budget_s > 0:
            tune_config.time_budget_s = time_budget_s + (DRAIN_GRACE_S if self.drain else 0)
            print(f"Using time budget: {time_budget_s / 3600:.4g} hours")

        # Create tuner with custom results directory
        tuner_kwargs: dict[str, Any] = {"trainable": trainable, "param_space": param_dict, "tune_config": tune_config}

        run_kwargs: dict[str, Any] = {}
        if self.drain:
            run_kwargs["stop"] = _DrainStopper()
        if self.run_id is not None:
            # A fixed place that survives the job, so that a requeued job can restore the experiment
            run_kwargs |= {"storage_path": str(self.output_dir.resolve()), "name": "ray"}
        elif self.ray_results_dir:
            run_kwargs["storage_path"] = self.ray_results_dir
        elif _slurm_allocation() is not None:
            run_kwargs["storage_path"] = str(self.ray_temp_dir / "results")
        if run_kwargs:
            tuner_kwargs["run_config"] = tune.RunConfig(**run_kwargs)

        experiment_dir = self.output_dir.resolve() / "ray"
        if self.run_id is not None and tune.Tuner.can_restore(str(experiment_dir)):
            print(f"Resuming the interrupted run in {experiment_dir}")
            tuner = tune.Tuner.restore(str(experiment_dir), trainable=trainable, param_space=param_dict)
        else:
            tuner = tune.Tuner(**tuner_kwargs)

        # Run optimization
        with clock:
            results = tuner.fit()
        if self.keep_best_weights_only:
            self._prune_unfinished_trials()

        # Stop performance monitoring if enabled
        if self.enable_performance_monitoring and self.performance_monitor:
            # Get total trials and time in simple one-liners
            total_trials = len(results)
            total_time = sum(result.metrics.get("time_total_s", 0.0) for result in results)  # pyrefly: ignore

            # Update performance monitor
            self.performance_monitor.run_count = total_trials
            self.performance_monitor.total_time = total_time

            performance_summary = self.performance_monitor.stop_monitoring()
            print("\nPerformance Summary:")
            print(f"  Total trials: {performance_summary['total_num_runs']}")
            print(f"  Average time per trial: {performance_summary['average_time_per_run_seconds']:.2f}s")
            print(f"  Total trial time: {performance_summary['total_run_time_hours']:.2f}h")

        # Check if any trials completed successfully
        if not results:
            raise RuntimeError("No trials completed successfully. Check the logs for more details.")

        try:
            trials = self._ended_trials(results)
            counts = collections.Counter(trial["outcome"] for trial in trials)
            print("Trials: " + ", ".join(f"{counts[name]} {name.replace('_', ' ')}" for name in OUTCOMES))
            completed = [trial for trial in trials if trial["outcome"] == COMPLETED]
            if not completed:
                raise RuntimeError("No trial completed.")
            select = min if self.mode == "min" else max
            best = select(completed, key=lambda trial: trial["result"][self.metric])
            best_config = best["settings"]
            best_value = best["result"][self.metric]
            print(f"Best {self.metric}: {best_value} (params: {best_config})")

            # Save results
            if self.save_final_config:  # Only False when unit testing
                # Save optimal parameters
                pair_ids_str = "".join(map(str, self.pair_ids)) if self.pair_ids else "all"
                self.blank_config["model"].pop("batch_id", None)
                self.blank_config["model"].pop("n_trials", None)
                self.blank_config["model"].pop("train_split", None)
                config_path = self._generate_config(
                    best_config,
                    self.blank_config,
                    f"optimal_params_{self.blank_config['dataset']['name']}_{pair_ids_str}",
                )
                print("Optimal parameters saved to:", config_path)
                if self.best_config_path is not None:
                    self._save_best_config(best["batch_id"], best_value, counts, clock.seconds())

                # Save tuning history
                history_path = self.output_dir / f"tuning_history_{self.model_name}.yaml"
                with open(history_path, "w") as f:
                    yaml.dump(
                        {
                            "best_config": best_config,
                            "best_value": best_value,
                            "all_results": results,
                            "final_config": self.blank_config,
                        },
                        f,
                    )
                print("Tuning history saved to:", history_path)
            else:
                print("Not saving results (unit testing mode).")
            if _slurm_allocation() is not None and self.run_id is not None:
                shutil.rmtree(experiment_dir, ignore_errors=True)
                shutil.rmtree(self.output_dir / "running", ignore_errors=True)
        except Exception as e:
            # If we can't get the best result, print all available results for debugging
            print("\nTuning failed. Available results:")
            for i, result in enumerate(results):  # pyrefly: ignore
                print(f"\nTrial {i}:")
                print(f"Config: {result.config}")
                print(f"Metrics: {result.metrics}")
                if hasattr(result, "error") and result.error:
                    print(f"Error: {result.error}")
            raise RuntimeError(f"Failed to get best result: {e!s}")

    @staticmethod
    def _to_grid(hyperparameters: dict[str, Any]) -> dict[str, Any]:
        r"""Turn an all-discrete search space into a grid that covers every combination once.

        Raises
        ------
        ValueError
            If the space is empty or a parameter is neither ``choice`` nor ``grid_search``.
        """
        grid = {}
        for name, value in hyperparameters.items():
            if value["type"] not in ("choice", "grid_search"):
                raise ValueError(f"exhaustive_grid needs discrete hyperparameters, but {name} is {value['type']}")
            grid[name] = {"type": "grid_search", "grid": value["choices" if value["type"] == "choice" else "grid"]}
        if not grid:
            raise ValueError("exhaustive_grid is set but there are no hyperparameters")
        return grid

    def _start_drain(self, time_budget_s: int) -> int:
        r"""Set the deadline of this run and reset the markers of running trials; return the time budget in seconds.

        The deadline is the end of the time budget or, in a Slurm job,
        `SAVE_RESERVE_S` before the end of the job, whichever comes first.
        """
        now = time.time()
        self.deadline = now + time_budget_s if time_budget_s > 0 else math.inf
        job_end = os.environ.get("SLURM_JOB_END_TIME")
        if job_end:
            self.deadline = min(self.deadline, float(job_end) - SAVE_RESERVE_S)
        running_dir = self.output_dir / "running"
        shutil.rmtree(running_dir, ignore_errors=True)
        running_dir.mkdir(parents=True)
        if math.isinf(self.deadline):
            self.deadline = None
            return time_budget_s
        return max(1, int(self.deadline - now))

    def _save_best_config(self, batch_id: str, score: float, counts: dict[str | None, int], seconds: float) -> None:
        r"""Write the best config, the trial it comes from, its score and the cost of the search to `best_config_path`."""
        assert self.best_config_path is not None
        path = Path(self.best_config_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        n_gpus = (_slurm_allocation() or {"gpus": 0})["gpus"]
        content = {
            **self.blank_config,
            "tuning": {
                "batch_id": batch_id,
                self.metric: float(score),
                "trials_succeeded": counts[COMPLETED],
                "trials_stopped_early": counts[STOPPED_EARLY],
                "trials_out_of_time": counts[OUT_OF_TIME],
                "trials_failed": counts[FAILED],
                "search_hours": round(seconds / 3600, 3),
                "gpu_hours": round(n_gpus * seconds / 3600, 3),
                "output_dir": str(self.output_dir),
            },
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(yaml.safe_dump(content, sort_keys=False))
        temporary.replace(path)
        print("Best config saved to:", path)

    @staticmethod
    def run_from_cli(description: str = "CTF Model Hyperparameter Tuner") -> None:
        r"""Run tuning from the command line.

        Parses CLI args (e.g. ``--config-path``, ``--time-budget-hours``),
        imports the model-local ``run_opt.main`` from the caller's directory,
        and runs `ModelTuner` for each specified config. For parallel runs
        across nodes, use SLURM scripts; this CLI is for single-node use.
        Exits with status 1 if tuning failed for any config file, for example
        because every trial failed.

        Parameters
        ----------
        description : str, optional
            Description for the argument parser. Default is
            ``"CTF Model Hyperparameter Tuner"``.

        Returns
        -------
        None
        """
        # Get the directory of the calling script
        # Assuming the calling script is in the model directory: optimize_parameters.py
        caller_frame = sys._getframe(1)
        caller_path = caller_frame.f_code.co_filename
        caller_dir = Path(caller_path).parent

        args = _build_parser(description).parse_args()

        # Prepare ASHA config if enabled
        asha_config = None
        if args.use_asha:
            asha_config = {
                "max_t": args.asha_max_t,
                "grace_period": args.asha_grace_period,
                "reduction_factor": args.asha_reduction_factor,
                "brackets": args.asha_brackets,
            }

        # Get config files
        if args.config_path:
            # Use the provided config file
            config_files = [Path(args.config_path)]
        else:
            # Find all config files in tuning_config directory relative to caller
            tuning_config_dir = caller_dir / "tuning_config"
            if not tuning_config_dir.exists():
                raise FileNotFoundError(
                    f"tuning_config directory not found at {tuning_config_dir}. "
                    f"Please provide --config-path or run from a model directory with tuning_config."
                )
            config_files = sorted(tuning_config_dir.glob("config_*.yaml"))
            if not config_files:
                raise FileNotFoundError(
                    f"No config_*.yaml files found in {tuning_config_dir}. "
                    f"Please provide --config-path or ensure tuning config files exist."
                )

        # Import the model-local run_opt.main; this assumes run_from_cli is
        # called from a model directory that contains run_opt.py.
        try:
            from run_opt import main as run_opt_main  # type: ignore[import] # TODO: how to handle this better?
        except ModuleNotFoundError as exc:  # pragma: no cover - runtime environment issue
            raise FileNotFoundError(
                "Could not import 'run_opt'. Make sure ModelTuner.run_from_cli() is "
                "called from a model directory that contains run_opt.py."
            ) from exc

        print(f"Found {len(config_files)} config file(s):")
        for i, cfg in enumerate(config_files, 1):
            print(f"  {i}. {cfg}")

        # Run tuning for each config file
        failed = []
        for i, config_path in enumerate(config_files, 1):
            print(f"\nRunning tuning with config file {i}/{len(config_files)}: {config_path}")
            try:
                # Load config to get dataset and pair_id info
                with open(config_path, "r") as f:
                    config = yaml.safe_load(f)
                dataset_name = config["dataset"]["name"]

                # Validate and parse pair_ids
                pair_ids = ModelTuner._parse_pair_ids(config["dataset"])
                pair_ids_str = "_".join(map(str, pair_ids)) if pair_ids else "all"
                print(f"Dataset: {dataset_name}, Pair ID: {pair_ids_str}")

                tuner = ModelTuner(
                    model_name=args.model_name,  # Pass None if not provided, ModelTuner will infer from config file or directory structure
                    config_path=str(config_path),
                    time_budget_hours=args.time_budget_hours,
                    use_asha=args.use_asha,
                    asha_config=asha_config,
                    mode=args.mode,
                    metric=args.metric,
                    gpus_per_trial=args.gpus_per_trial,
                    enable_performance_monitoring=args.enable_performance_monitoring,
                    performance_output_dir=args.performance_output_dir,
                    ray_results_dir=args.ray_results_dir,
                    run_opt_main=run_opt_main,
                    cpus_per_trial=args.cpus_per_trial,
                    run_id=args.run_id,
                    drain=args.drain,
                    best_config_path=args.best_config_path,
                    stop_weak_trials=args.stop_weak_trials,
                    keep_best_weights_only=args.keep_best_weights_only,
                )
                tuner.run_optimization()
            except Exception as e:
                print(f"Error tuning with config file {config_path}: {e!s}")
                failed.append(str(config_path))
                if i < len(config_files):
                    print("Continuing with next config file...")
        if failed:
            sys.exit(f"Tuning failed for: {', '.join(failed)}")


if __name__ == "__main__":
    ModelTuner.run_from_cli()
