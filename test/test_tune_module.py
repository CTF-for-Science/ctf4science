import contextlib
import io
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from ctf4science import tune_module as tm
from ctf4science.data_module import get_config
from ctf4science.eval_module import SCORE_MIN
from ctf4science.tune_module import ModelTuner, _build_parser


def _make_tuner(dataset_name, pair_ids, mode):
    """Build a ModelTuner without running __init__ (which starts Ray), with the attributes the helpers use."""
    tuner = ModelTuner.__new__(ModelTuner)
    tuner.hp_config = {"dataset": {"name": dataset_name}}
    tuner.pair_ids = pair_ids
    tuner.dataset_config = get_config(dataset_name)
    tuner.tuning_metric = tuner.dataset_config.get("tuning_metric")
    tuner.drain = False
    tuner.mode = ModelTuner._resolve_mode(mode, tuner.dataset_config)
    return tuner


class TestTuneModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.top_dir = Path(cls.temp_dir.name)
        cls.patcher = patch("ctf4science.data_module.top_dir", cls.top_dir)
        cls.patcher.start()

        pairs = [
            {"id": 1, "metrics": ["mae", "rmse", "mase"]},
            {"id": 2, "metrics": ["mae", "rmse", "mase"]},
            {"id": 3, "metrics": ["mae", "rmse"]},
        ]
        datasets = {
            # Default dataset: no lower_is_better, no tuning_metric
            "plain": {"pairs": pairs},
            # Lower-is-better dataset that tunes on one metric
            "errors": {"lower_is_better": True, "tuning_metric": "mae", "pairs": pairs},
            "errors_bad_metric": {"lower_is_better": True, "tuning_metric": "mase", "pairs": pairs},
            "explicit_false": {"lower_is_better": False, "pairs": pairs},
        }
        for name, config in datasets.items():
            (cls.top_dir / "data" / name).mkdir(parents=True, exist_ok=True)
            with open(cls.top_dir / "data" / name / f"{name}.yaml", "w") as f:
                yaml.dump(config, f)

        cls.results = {
            "pairs": [
                {"pair_id": 1, "metrics": {"mae": 1.0, "rmse": 2.0, "mase": 3.0}},
                {"pair_id": 2, "metrics": {"mae": 4.0, "rmse": 5.0, "mase": 6.0}},
            ]
        }

    @classmethod
    def tearDownClass(cls):
        cls.patcher.stop()
        cls.temp_dir.cleanup()

    # _resolve_mode

    def test_mode_from_lower_is_better(self):
        self.assertEqual(ModelTuner._resolve_mode(None, get_config("errors")), "min")

    def test_mode_default_max(self):
        self.assertEqual(ModelTuner._resolve_mode(None, get_config("plain")), "max")
        self.assertEqual(ModelTuner._resolve_mode(None, get_config("explicit_false")), "max")

    def test_explicit_mode_wins(self):
        self.assertEqual(ModelTuner._resolve_mode("max", get_config("errors")), "max")
        self.assertEqual(ModelTuner._resolve_mode("min", get_config("plain")), "min")

    # CLI and __init__ wiring

    def test_cli_mode_defaults_to_none(self):
        """--mode defaults to None, so ModelTuner reads the mode from the dataset."""
        parser = _build_parser("test")
        self.assertIsNone(parser.parse_args([]).mode)
        self.assertEqual(parser.parse_args(["--mode", "max"]).mode, "max")

    def _init_tuner(self, dataset_name, mode=None):
        """Run the real ModelTuner.__init__ without starting Ray, writing its output directory to the temp dir."""
        config_path = self.top_dir / f"tune_{dataset_name}.yaml"
        hp_config = {
            "dataset": {"name": dataset_name, "pair_id": [1, 2]},
            "model": {"name": "TestModel"},
            "hyperparameters": {"alpha": {"type": "uniform", "lower_bound": 0.0, "upper_bound": 1.0}},
        }
        with open(config_path, "w") as f:
            yaml.dump(hp_config, f)
        with (
            patch("ctf4science.tune_module.ray.is_initialized", return_value=True),
            patch("ctf4science.tune_module.top_dir", self.top_dir),
        ):
            tuner = ModelTuner(config_path=str(config_path), mode=mode, run_opt_main=lambda path: None)
        self.assertTrue(tuner.output_dir.is_relative_to(self.top_dir))
        return tuner

    def test_init_mode_from_dataset(self):
        """The real __init__ resolves the mode and failure score from the dataset YAML."""
        tuner = self._init_tuner("errors")
        self.assertEqual(tuner.mode, "min")
        self.assertEqual(tuner.failure_score, -SCORE_MIN * 2)  # one tuning_metric for each of 2 pairs

        tuner = self._init_tuner("plain")
        self.assertEqual(tuner.mode, "max")
        self.assertEqual(tuner.failure_score, SCORE_MIN * 6)  # 3 metrics for each of 2 pairs

        # An explicit mode wins
        self.assertEqual(self._init_tuner("errors", mode="max").mode, "max")

    # _sum_results

    def test_sum_results_all_metrics(self):
        tuner = _make_tuner("plain", [1, 2], None)
        self.assertEqual(tuner._sum_results(self.results), 21.0)

    def test_sum_results_tuning_metric(self):
        tuner = _make_tuner("errors", [1, 2], None)
        self.assertEqual(tuner._sum_results(self.results), 5.0)

    def test_sum_results_tuning_metric_missing(self):
        tuner = _make_tuner("errors", [1, 2], None)
        results = {"pairs": [{"pair_id": 1, "metrics": {"rmse": 2.0}}, {"pair_id": 2, "metrics": {"mae": 4.0}}]}
        with self.assertRaises(KeyError):
            tuner._sum_results(results)

    def test_sum_results_missing_pair(self):
        """Results that do not cover every tuned pair raise, instead of giving a smaller sum."""
        incomplete = {"pairs": self.results["pairs"][:1]}
        for dataset_name, pair_ids, results in (
            ("errors", [1, 2], incomplete),
            ("errors", [1, 2], {"pairs": []}),
            ("plain", [1, 2], incomplete),
            ("errors", None, self.results),  # all pairs tuned, but pair 3 is missing
        ):
            with (
                self.subTest(dataset=dataset_name, pair_ids=pair_ids, n_results=len(results["pairs"])),
                self.assertRaisesRegex(ValueError, "no entry for tuned pair"),
            ):
                _make_tuner(dataset_name, pair_ids, None)._sum_results(results)

    # _objective

    def _objective_score(self, dataset_name, mode, results):
        """Run `_objective` for one trial whose run_opt writes `results`, without Ray or a model."""
        tuner = _make_tuner(dataset_name, [1, 2], mode)
        tuner.metric = "score"
        tuner.failure_score = tuner._failure_score()
        tuner.blank_config = {"model": {}}
        tuner._generate_config = lambda config, template, name: str(self.top_dir / f"{name}.yaml")

        def run_opt_main(config_path):
            with open(results_path, "w") as f:
                yaml.dump(results, f)

        # _objective reads results_<trial>.yaml next to the file that defines run_opt_main
        run_opt_main.__code__ = run_opt_main.__code__.replace(co_filename=str(self.top_dir / "run_opt.py"))
        results_path = self.top_dir / "results_trial0.yaml"
        tuner._run_opt_main = run_opt_main
        context = MagicMock()
        context.get_trial_id.return_value = "trial0"
        with patch("ctf4science.tune_module.tune.get_context", return_value=context):
            score = tuner._objective({})[tuner.metric]
        self.assertFalse(results_path.exists())
        return score, tuner.failure_score

    def test_objective_marks_failure(self):
        """Failed trials are marked, so that a run in which every trial failed can be recognised."""
        tuner = _make_tuner("errors", [1, 2], None)
        tuner.metric, tuner.failure_score, tuner.blank_config = "score", 200.0, {"model": {}}
        tuner._generate_config = lambda config, template, name: "unused"

        def broken(config_path):
            raise RuntimeError("diverged")

        tuner._run_opt_main = broken
        with patch("ctf4science.tune_module.tune.get_context"), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tuner._objective({}), {"score": 200.0, "trial_failed": True})

    def test_drain(self):
        """With drain, a trial that would not fit before the deadline is skipped; others record their duration."""
        tuner = _make_tuner("errors", [1, 2], None)
        tuner.metric, tuner.drain = "score", True
        tuner.output_dir = self.top_dir / "drain"
        with patch.dict("os.environ", {"SLURM_JOB_END_TIME": str(time.time() + 1000 + tm.SAVE_RESERVE_S)}):
            self.assertAlmostEqual(tuner._start_drain(3600), 1000, delta=2)  # the job ends before the budget does
            self.assertAlmostEqual(tuner._start_drain(500), 500, delta=1)
        calls = []
        tuner._run_trial = lambda config: calls.append(config) or {"score": 1.0}
        context = MagicMock()
        context.get_trial_id.return_value = "t0"
        with patch("ctf4science.tune_module.tune.get_context", return_value=context):
            self.assertEqual(tuner._objective({}), {"score": 1.0})  # the first trial always starts
            times = tuner.output_dir / "trial_seconds.txt"
            self.assertEqual(len(times.read_text().split()), 1)
            self.assertEqual(list((tuner.output_dir / "running").iterdir()), [])
            times.write_text("100\n450\n")  # 1.2 x 450 s does not fit in 500 s
            result = tuner._objective({})
        self.assertTrue(math.isnan(result["score"]) and result["trial_skipped"])
        self.assertEqual(len(calls), 1)
        stopper = tm._DrainStopper()
        stopper("t0", {"score": 1.0})
        self.assertFalse(stopper.stop_all())
        stopper("t1", result)
        self.assertTrue(stopper.stop_all())

    # Slurm resources, grids, empty spaces

    def test_slurm_allocation(self):
        """Ray gets the job's CPUs, GPUs and memory, and nothing changes outside of Slurm."""
        tuner = _make_tuner("errors", [1, 2], None)
        tuner.cpus_per_trial = 2
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(tm._slurm_allocation())
            self.assertEqual(tuner._slurm_ray_kwargs(), {})
        env = {
            "SLURM_JOB_ID": "7",
            "SLURM_CPUS_PER_TASK": "6",
            "SLURM_CPUS_ON_NODE": "8",
            "SLURM_MEM_PER_NODE": "10240",
            "SLURM_GPUS_ON_NODE": "1",
            "TMPDIR": "/scratch/x",
        }
        with patch.dict("os.environ", env, clear=True):
            kwargs = tuner._slurm_ray_kwargs()
        self.assertEqual((kwargs["num_cpus"], kwargs["num_gpus"], kwargs["address"]), (6, 1, "local"))
        self.assertEqual(kwargs["object_store_memory"], int(0.3 * 10 * 1024**3))
        self.assertEqual(kwargs["_temp_dir"], "/scratch/x/ray7")
        self.assertEqual(kwargs["runtime_env"]["env_vars"]["OMP_NUM_THREADS"], "2")
        with patch.dict("os.environ", {"SLURM_JOB_ID": "7", "SLURM_CPUS_ON_NODE": "3"}, clear=True):
            self.assertEqual(tm._slurm_allocation(), {"cpus": 3, "gpus": 0, "memory": 0})

    def test_get_resources(self):
        """The split without --cpus-per-trial is unchanged; an explicit share is used as given."""
        tuner = _make_tuner("errors", [1, 2], None)
        for total, cpus, gpus, expected in (
            ({"CPU": 10}, None, 0, {"cpu": 2, "gpu": 0}),
            ({"CPU": 10, "GPU": 2}, None, 0, {"cpu": 8, "gpu": 2}),
            ({"CPU": 10, "GPU": 2}, None, 1, {"cpu": 4, "gpu": 1}),
            ({"CPU": 10, "GPU": 1}, 5, 0.5, {"cpu": 5, "gpu": 0.5}),
            ({"CPU": 4}, 8, 0, {"cpu": 4, "gpu": 0}),
        ):
            tuner.cpus_per_trial, tuner.gpus_per_trial = cpus, gpus
            with (
                self.subTest(total=total, cpus=cpus),
                patch("ctf4science.tune_module.ray.cluster_resources", return_value=total),
                patch("builtins.print"),
            ):
                self.assertEqual(tuner._get_resources(), expected)

    def test_exhaustive_grid(self):
        space = {"a": {"type": "choice", "choices": [1, 2]}, "b": {"type": "grid_search", "grid": [3, 4, 5]}}
        grid = ModelTuner._to_grid(space)
        self.assertEqual({k: v["grid"] for k, v in grid.items()}, {"a": [1, 2], "b": [3, 4, 5]})
        self.assertEqual({v["type"] for v in grid.values()}, {"grid_search"})
        with self.assertRaisesRegex(ValueError, "discrete"):
            ModelTuner._to_grid(space | {"c": {"type": "uniform", "lower_bound": 0, "upper_bound": 1}})
        with self.assertRaisesRegex(ValueError, "no hyperparameters"):
            ModelTuner._to_grid({})

    def test_config_without_hyperparameters(self):
        """A missing or empty hyperparameters section is accepted (single trial)."""
        for section in ({}, {"hyperparameters": None}, {"hyperparameters": {}}):
            config_path = self.top_dir / "empty.yaml"
            config_path.write_text(yaml.dump({"dataset": {"name": "errors"}, "model": {"name": "M"}, **section}))
            with (
                patch("ctf4science.tune_module.ray.is_initialized", return_value=True),
                patch("ctf4science.tune_module.top_dir", self.top_dir),
            ):
                tuner = ModelTuner(config_path=str(config_path), run_opt_main=lambda path: None, run_id="fixed")
            self.assertEqual(tuner.param_space, {})
            self.assertEqual(tuner.output_dir.name, "fixed")

    def test_objective_missing_pair_scores_failure(self):
        """A trial whose results miss a tuned pair gets the failure score, in both modes."""
        incomplete = {"pairs": self.results["pairs"][:1]}
        for mode in ("min", "max"):
            for results in (incomplete, {"pairs": []}):
                with self.subTest(mode=mode, n_results=len(results["pairs"])):
                    score, failure_score = self._objective_score("errors", mode, results)
                    self.assertEqual(score, failure_score)
                    self.assertEqual(failure_score, SCORE_MIN * 2 if mode == "max" else -SCORE_MIN * 2)

    def test_objective_complete_results_unchanged(self):
        """Results covering every tuned pair are summed as before."""
        self.assertEqual(self._objective_score("errors", None, self.results)[0], 5.0)
        self.assertEqual(self._objective_score("plain", None, self.results)[0], 21.0)

    # _failure_score

    def test_failure_score_all_metrics(self):
        # 3 + 3 + 2 metrics over all pairs
        self.assertEqual(_make_tuner("plain", None, None)._failure_score(), SCORE_MIN * 8)
        self.assertEqual(_make_tuner("plain", [1, 3], "min")._failure_score(), -SCORE_MIN * 5)

    def test_failure_score_tuning_metric(self):
        # One metric per tuned pair; mode resolved to min from lower_is_better
        self.assertEqual(_make_tuner("errors", [1, 2], None)._failure_score(), -SCORE_MIN * 2)
        self.assertEqual(_make_tuner("errors", None, None)._failure_score(), -SCORE_MIN * 3)
        self.assertEqual(_make_tuner("errors", [1, 2], "max")._failure_score(), SCORE_MIN * 2)

    def test_failure_score_tuning_metric_not_in_pair(self):
        # Pair 3 does not list mase
        self.assertEqual(_make_tuner("errors_bad_metric", [1, 2], None)._failure_score(), -SCORE_MIN * 2)
        with self.assertRaises(ValueError):
            _make_tuner("errors_bad_metric", [1, 3], None)._failure_score()

    def test_failure_score_unknown_pairs(self):
        with self.assertRaises(ValueError):
            _make_tuner("plain", [99], None)._failure_score()

    # _parse_pair_ids

    def test_parse_pair_ids(self):
        self.assertIsNone(ModelTuner._parse_pair_ids({"pair_id": "all"}))
        self.assertIsNone(ModelTuner._parse_pair_ids({}))
        self.assertEqual(ModelTuner._parse_pair_ids({"pair_id": 4}), [4])
        self.assertEqual(ModelTuner._parse_pair_ids({"pair_id": [1, 3]}), [1, 3])

    def test_parse_pair_ids_range(self):
        self.assertEqual(ModelTuner._parse_pair_ids({"pair_id": "1-6"}), [1, 2, 3, 4, 5, 6])
        self.assertEqual(ModelTuner._parse_pair_ids({"pair_id": "7-7"}), [7])

    def test_parse_pair_ids_invalid(self):
        for bad in ["1-a", "1-2-3", "x", 1.5, [1, "2"]]:
            with self.subTest(pair_id=bad), self.assertRaises(ValueError):
                ModelTuner._parse_pair_ids({"pair_id": bad})


if __name__ == "__main__":
    unittest.main()
