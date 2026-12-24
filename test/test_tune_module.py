import contextlib
import io
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from ctf4science import tune_module as tm
from ctf4science import windowed_runner as wr
from ctf4science.data_module import get_config
from ctf4science.eval_module import SCORE_MIN
from ctf4science.trial_control import TrialStopped, load_records, reports_progress_path, save_record
from ctf4science.tune_module import ModelTuner, _build_parser


def _make_tuner(dataset_name, pair_ids, mode):
    """Build a ModelTuner without running __init__ (which starts Ray), with the attributes the helpers use."""
    tuner = ModelTuner.__new__(ModelTuner)
    tuner.hp_config = {"dataset": {"name": dataset_name}}
    tuner.pair_ids = pair_ids
    tuner.dataset_config = get_config(dataset_name)
    tuner.tuning_metric = tuner.dataset_config.get("tuning_metric")
    tuner.drain = tuner.stop_weak_trials = tuner.keep_best_weights_only = False
    tuner.output_dir = Path("results")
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

    def _init_tuner(self, dataset_name, mode=None, **options):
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
            tuner = ModelTuner(config_path=str(config_path), mode=mode, run_opt_main=lambda path: None, **options)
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
        results_path = self.top_dir / f"results_{tuner._batch_id('trial0')}.yaml"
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

    def _drain_tuner(self, name, budget_s=500, **options):
        """Return a tuner with drain whose trials get the score of their setting `score`, without Ray or a model."""
        tuner = _make_tuner("errors", [1, 2], None)
        tuner.metric, tuner.drain, tuner.output_dir = "score", True, self.top_dir / name
        tuner.hp_config["model"] = {"name": "Net"}
        for key, value in options.items():
            setattr(tuner, key, value)
        tuner._run_trial = lambda config, batch_id: dict(config)
        tuner._start_drain(budget_s)
        return tuner

    @staticmethod
    def _run(tuner, trial_id, result):
        """Run the objective for one trial that ends with `result`."""
        context = MagicMock()
        context.get_trial_id.return_value = trial_id
        with patch("ctf4science.tune_module.tune.get_context", return_value=context):
            return tuner._objective(result)

    def test_deadline(self):
        """The deadline is the end of the time budget or shortly before the end of the job."""
        tuner = self._drain_tuner("deadline")
        with patch.dict("os.environ", {"SLURM_JOB_END_TIME": str(time.time() + 1000 + tm.SAVE_RESERVE_S)}):
            self.assertAlmostEqual(tuner._start_drain(3600), 1000, delta=2)  # the job ends before the budget does
            self.assertAlmostEqual(tuner._start_drain(500), 500, delta=1)

    def test_drain(self):
        """Without progress reports, a trial that would not fit before the deadline is skipped."""
        tuner = self._drain_tuner("drain")
        self.assertEqual(self._run(tuner, "t0", {"score": 1.0}), {"score": 1.0})  # the first trial always starts
        self.assertEqual(len(load_records(tuner.output_dir)), 1)
        self.assertEqual(list((tuner.output_dir / "running").iterdir()), [])
        save_record(tuner.output_dir, "long", {"batch_id": "long", "outcome": "completed", "seconds": 450})
        result = self._run(tuner, "t1", {"score": 2.0})  # 1.2 x 450 s does not fit in 500 s
        self.assertTrue(math.isnan(result["score"]) and result["trial_skipped"])
        self.assertEqual(len(load_records(tuner.output_dir)), 2)
        stopper = tm._DrainStopper()
        stopper("t0", {"score": 1.0})
        self.assertFalse(stopper.stop_all())
        stopper("t1", result)
        self.assertTrue(stopper.stop_all())

    def test_drain_with_progress_reports(self):
        """Trials that stop themselves in time start, unless even the fastest one would not fit."""
        tuner = self._drain_tuner("progress")
        reports_progress_path(tuner.output_dir).touch()
        records = [
            {"outcome": "completed", "seconds": 450},
            {"outcome": "completed", "seconds": 300},
            {"outcome": "stopped_early", "seconds": 60},
        ]
        for time_left, records_so_far, starts in (
            (1, [], True),
            (310, records, True),
            (290, records, False),
            (130, records[2:], True),
            (tm.MIN_START_S - 1, records[2:], False),
        ):
            with self.subTest(time_left=time_left, n_records=len(records_so_far)):
                self.assertEqual(tuner._may_start(tuner.deadline - time_left, records_so_far), starts)

    def test_interrupted_trial_leaves_no_record(self):
        """A trial that is killed runs again when the search resumes; one that had ended does not."""
        tuner = self._drain_tuner("interrupted")
        done = tuner._run_trial

        def killed(config, batch_id):
            raise KeyboardInterrupt

        tuner._run_trial = killed
        with self.assertRaises(KeyboardInterrupt):
            self._run(tuner, "t0", {"score": 1.0})
        self.assertEqual(load_records(tuner.output_dir), [])
        self.assertEqual(list((tuner.output_dir / "running").iterdir()), [])
        tuner._run_trial = done
        self.assertEqual(self._run(tuner, "t0", {"score": 1.0}), {"score": 1.0})
        tuner._run_trial = killed
        self.assertEqual(self._run(tuner, "t0", {"score": 1.0}), {"score": 1.0})

    def test_batch_id(self):
        """Searches that get the same trial IDs from Ray use different files; a resumed search uses its old ones."""
        ids = set()
        for pair_ids, run in (([1], "a"), ([2], "a"), ([1], "b"), (None, "a")):
            tuner = _make_tuner("errors", pair_ids, None)
            tuner.output_dir = self.top_dir / "ids" / str(pair_ids) / run
            ids.add(tuner._batch_id("abcde_00000"))
            self.assertEqual(tuner._batch_id("abcde_00000"), tuner._batch_id("abcde_00000"))
        self.assertEqual(len(ids), 4)
        self.assertTrue(all(i.startswith("abcde_00000_pair") and wr._folder_name(i, "id") == i for i in ids))

    def test_stopped_trial(self):
        """A stopped trial gets the score NaN and its outcome, not the failure score."""
        tuner = _make_tuner("errors", [1, 2], None)
        tuner.metric, tuner.failure_score, tuner.blank_config = "score", 200.0, {"model": {}}
        tuner._generate_config = lambda config, template, name: str(self.top_dir / "unused")

        def stopped(config_path):
            raise TrialStopped("out_of_time", "too slow")

        tuner._run_opt_main = stopped
        with patch("ctf4science.tune_module.tune.get_context"), patch("builtins.print"):
            result = tuner._objective({})
        self.assertTrue(math.isnan(result["score"]))
        self.assertEqual(tuner._outcome(result), "out_of_time")
        self.assertEqual(tuner._outcome({"score": 200.0, "trial_failed": True}), "failed")
        self.assertEqual(tuner._outcome({"score": 1.0}), "completed")
        self.assertIsNone(tuner._outcome({"score": math.nan, "trial_skipped": True}))

    def _make_weights(self, batch_id):
        path = self.top_dir / "results/errors/Net/validation" / batch_id / "zs_h1/checkpoint/pretrained.pt"
        path.parent.mkdir(parents=True)
        path.write_text("weights")
        path.with_name("fit_log.json").write_text("log")
        return path

    def test_only_the_best_weights_stay(self):
        """After every trial, only the best completed one so far has weights. Other searches are not touched."""
        tuner = self._drain_tuner("prune", keep_best_weights_only=True)
        other_search = self._make_weights("t0")
        nan = math.nan
        failed = {"score": 0.0, "trial_failed": True}  # even with a good score
        results = [
            ({"score": nan, "trial_stopped": "stopped_early"}, []),
            ({"score": 3.0}, [1]),
            ({"score": 4.0}, [1]),
            (failed, [1]),
            ({"score": 2.0}, [4]),
            ({"score": 2.0}, [4, 5]),  # the tuner may select either
            ({"score": 1.0}, [6]),
        ]
        paths = []
        with patch.object(wr, "top_dir", self.top_dir):
            for i, (result, expected) in enumerate(results):
                paths.append(self._make_weights(tuner._batch_id(f"t{i}")))
                self._run(tuner, f"t{i}", result)
                self.assertEqual([j for j, path in enumerate(paths) if path.exists()], expected)
            self._run(tuner, "t6", {"score": 1.0})  # a resumed search may report a trial again
        self.assertTrue(paths[6].exists() and other_search.exists())
        self.assertTrue(all(path.with_name("fit_log.json").exists() for path in paths))

    def test_last_trial_counts_even_if_ray_misses_it(self):
        """A trial is marked as running until its weights are sorted out, and the best one comes from the records."""
        tuner = self._drain_tuner("last", keep_best_weights_only=True)
        running = []
        prune = tuner._prune_weights

        def check_marker(batch_id, result):
            running.append([path.name for path in (tuner.output_dir / "running").iterdir()])
            prune(batch_id, result)

        tuner._prune_weights = check_marker
        with patch.object(wr, "top_dir", self.top_dir):
            paths = [self._make_weights(tuner._batch_id(f"t{i}")) for i in range(2)]
            self._run(tuner, "t0", {"score": 2.0})
            self._run(tuner, "t1", {"score": 1.0})
        self.assertEqual(running, [[tuner._batch_id("t0")], [tuner._batch_id("t1")]])
        self.assertEqual([path.exists() for path in paths], [False, True])
        # Ray ended the experiment before it received the second result
        ray_results = [MagicMock(metrics={"score": 2.0, "trial_id": "t0"}, config={"score": 2.0})]
        trials = tuner._ended_trials(ray_results)
        self.assertEqual(
            {t["batch_id"]: t["result"]["score"] for t in trials},
            {tuner._batch_id("t0"): 2.0, tuner._batch_id("t1"): 1.0},
        )
        tuner.drain = False  # then there are no records
        self.assertEqual([t["settings"] for t in tuner._ended_trials(ray_results)], [{"score": 2.0}])

    def test_unfinished_trials_lose_their_weights(self):
        tuner = self._drain_tuner("unfinished", keep_best_weights_only=True)
        interrupted, best, other_search = tuner._batch_id("t0"), tuner._batch_id("t1"), "t0_pair1_2_abcdef"
        paths = {name: self._make_weights(name) for name in (interrupted, best, other_search)}
        for name in paths:
            (tuner.output_dir / f"hp_config_{name}.yaml").touch()
        (tuner.output_dir / "best_trials.json").write_text(json.dumps({"score": 1.0, "batch_ids": [best]}))
        with patch.object(wr, "top_dir", self.top_dir):
            tuner._prune_unfinished_trials()
        self.assertEqual([name for name, path in paths.items() if path.exists()], [best, other_search])

    def test_new_options_need_drain(self):
        for option in ("stop_weak_trials", "keep_best_weights_only"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "need drain"):
                self._init_tuner("errors", **{option: True})

    # Whole searches with Ray

    def _search(self, run_id, trials, budget_s=600):
        """Run a search with Ray, two trials at a time; `trials` holds (final error, seconds per step) of each."""
        top_dir = str(self.top_dir)

        def run_opt_main(config_path):
            # Runs in a process of its own, so nothing that the test has patched applies here
            import time
            from pathlib import Path

            import yaml

            from ctf4science import trial_control, windowed_runner

            windowed_runner.top_dir = Path(top_dir)
            model = yaml.safe_load(Path(config_path).read_text())["model"]
            error, seconds = model["trial"]
            batch_id = model["batch_id"]
            weights = Path(top_dir) / "results/errors/Net/validation" / batch_id / "zs_h1/checkpoint/pretrained.pt"
            weights.parent.mkdir(parents=True)
            weights.write_text("weights")
            control = trial_control.current()
            control.begin(10)
            for step in range(1, 11):
                control.check_time()
                time.sleep(seconds)
                if step < 10:
                    control.report(step, error, 0.0)
            control.finish(error)
            if error < 0:
                raise RuntimeError("broken")
            content = {"pairs": [{"pair_id": 1, "metrics": {"mae": error}}]}
            (Path(top_dir) / f"results_{batch_id}.yaml").write_text(yaml.safe_dump(content))

        run_opt_main.__code__ = run_opt_main.__code__.replace(co_filename=str(self.top_dir / "run_opt.py"))
        config_path, best_path = self.top_dir / f"{run_id}.yaml", self.top_dir / f"{run_id}.best.yaml"
        space = {"trial": {"type": "choice", "choices": [list(trial) for trial in trials]}}
        config = {
            "dataset": {"name": "errors", "pair_id": [1]},
            "model": {"name": "Net", "exhaustive_grid": True},
            "hyperparameters": space,
        }
        config_path.write_text(yaml.safe_dump(config))
        with patch("ctf4science.tune_module.top_dir", self.top_dir):
            tuner = ModelTuner(
                config_path=str(config_path),
                run_opt_main=run_opt_main,
                cpus_per_trial=1,
                run_id=run_id,
                time_budget_hours=budget_s / 3600,
                drain=True,
                stop_weak_trials=True,
                keep_best_weights_only=True,
                best_config_path=str(best_path),
            )
            tuner.run_optimization()
        kept = (self.top_dir / "results/errors/Net/validation").glob(f"*{tuner._batch_id('')}/zs_h1/checkpoint/*.pt")
        return tuner, yaml.safe_load(best_path.read_text()), [path.parts[-4] for path in kept]

    # Ray leaves the log files of a trial open when a search ends before all trials
    @pytest.mark.filterwarnings("ignore::ResourceWarning", "ignore::pytest.PytestUnraisableExceptionWarning")
    def test_search(self):
        """Early stopping, time limits and deletion of weights work with trials that run at the same time."""
        tm.ray.init(num_cpus=2, include_dashboard=False)
        self.addCleanup(tm.ray.shutdown)

        errors = [0.5, 0.4, 0.3, 0.2, 0.9, 0.8, 0.1, 0.7, -1.0]
        tuner, best, kept = self._search("weak", [(error, 0.1) for error in errors])
        outcomes = {r["settings"]["trial"][0]: r["outcome"] for r in load_records(tuner.output_dir)}
        self.assertEqual(set(outcomes), set(errors))
        self.assertEqual((outcomes[0.1], outcomes[-1.0]), ("completed", "failed"))
        self.assertEqual({outcomes[0.9], outcomes[0.8], outcomes[0.7]}, {"stopped_early"})
        tuning = best["tuning"]
        self.assertEqual((best["model"]["trial"][0], tuning["score"]), (0.1, 0.1))
        self.assertEqual(kept, [tuning["batch_id"]])
        self.assertEqual(tuning["trials_succeeded"], list(outcomes.values()).count("completed"))
        self.assertEqual(tuning["trials_stopped_early"], list(outcomes.values()).count("stopped_early"))
        self.assertEqual((tuning["trials_failed"], tuning["trials_out_of_time"]), (1, 0))
        self.assertGreater(tuning["search_hours"], 0)
        self.assertEqual(list(self.top_dir.glob("results_*.yaml")), [])

        # The first trial would need 100 s and 60 s for its validation, so it stops itself. The third does not start,
        # because less than 2 minutes are left.
        tuner, best, kept = self._search("time", [(0.1, 10), (0.2, 0.1), (0.3, 0.1)], budget_s=110)
        outcomes = {r["settings"]["trial"][0]: r["outcome"] for r in load_records(tuner.output_dir)}
        self.assertEqual(outcomes, {0.1: "out_of_time", 0.2: "completed"})
        self.assertEqual((best["tuning"]["score"], best["tuning"]["trials_out_of_time"]), (0.2, 1))
        self.assertEqual(kept, [best["tuning"]["batch_id"]])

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
