import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import yaml

from ctf4science import trial_control
from ctf4science import windowed_runner as wr
from ctf4science.data_module import load_validation_forecast_windows
from ctf4science.eval_module import evaluate_custom
from ctf4science.windowed_rescore import main as rescore_main
from ctf4science.windowed_rescore import rescore

SOURCE_IDS = [f"src{i}" for i in range(4)]
TARGET_IDS = [f"tgt{i}" for i in range(5)]
ROWS = {"sources": 35_039, "octdec": 8_832, "year2": 35_040}
FIRST_STEP = {"sources": 1, "octdec": 26_208, "year2": 35_040}
TARGET = 3


def _pairs():
    pairs = []
    for few_shot in (False, True):
        for task in ("G1", "G2", "G3"):
            for excitation in ("PI", "RW"):
                pair = {
                    "id": len(pairs) + 1,
                    "train": ["sources.npz"] + ([f"targets_{excitation}_octdec.npz"] if few_shot else []),
                    "test": f"targets_{excitation}_year2.npz",
                    "horizon": 1 if task == "G1" else 96,
                    "metrics": ["mae", "rmse", "mase"],
                }
                if task != "G1":
                    pair["covariates"] = "exact" if task == "G2" else "noisy"
                if task == "G3":
                    pair["noisy_weather"] = f"targets_{excitation}_year2_noisy_weather.npz"
                pairs.append(pair)
    return pairs


class Recorder:
    """Base of the test models: persistence that records how it was called."""

    calls: ClassVar[list] = []
    fits: ClassVar[list] = []

    def __init__(self, config, group):
        self.config, self.group = config, group

    def fit(self, train_data):
        type(self).fits.append((self.group.name, [a.shape for a in train_data]))
        (self.group.checkpoint_dir / "state.txt").write_text(self.group.name)

    def predict(self, lookback, covariates, buildings):
        assert not lookback.flags.writeable
        type(self).calls.append((self.group.name, lookback.shape, buildings.tolist()))
        horizon = self.group.horizon
        assert (covariates is None) == (horizon == 1)
        if covariates is not None:
            assert covariates.shape == (len(lookback), horizon, len(buildings), 4)
        return np.repeat(lookback[:, -1:, :, TARGET], horizon, axis=1)


class WeatherModel(Recorder):
    """Uses the covariates, so exact and noisy weather give different forecasts."""

    def predict(self, lookback, covariates, buildings):
        base = super().predict(lookback, covariates, buildings)
        return base if covariates is None else base + 0.1 * covariates[..., 2]


class PairwiseModel(WeatherModel):
    """Acts like a model with an independently fitted context for every task."""

    fit_each_pair = True
    fitted: ClassVar[list] = []

    def fit(self, train_data):
        assert len(self.group.pair_ids) == 1
        assert self.group.zero_shot_dir is None
        super().fit(train_data)
        self.fitted.append((self.group, tuple(float(a[0, 0, TARGET]) for a in train_data)))

    def predict(self, lookback, covariates, buildings):
        assert not isinstance(covariates, list)
        return super().predict(lookback, covariates, buildings)


class WindowedRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.top = Path(cls.temp_dir.name)
        cls.patchers = [
            patch(f"ctf4science.{m}.top_dir", cls.top) for m in ("data_module", "eval_module", "windowed_runner")
        ]
        for p in cls.patchers:
            p.start()
        data = cls.top / "data" / "bld"
        rng = np.random.default_rng(0)
        cls.arrays, shapes, starts = {}, {}, {}
        files = {"sources": ("train", 12)}
        for e in ("PI", "RW"):
            files |= {f"targets_{e}_octdec": ("train", 5), f"targets_{e}_year2": ("test", 5)}
        for stem, (folder, columns) in files.items():
            kind = stem.rsplit("_", 1)[-1]
            array = rng.normal(size=(ROWS[kind], columns, 5)).astype(np.float32)
            # Channel 0 holds the step of every row, so a window's position can be read from its lookback
            array[:, :, 0] = (FIRST_STEP[kind] + np.arange(ROWS[kind]))[:, None]
            array[:, :, TARGET] = np.cumsum(array[:, :, TARGET], axis=0) * 0.01 + 290
            for name, content in ((stem, array), (f"{stem}_noisy_weather", array[..., :3] + 1)):
                (data / folder).mkdir(parents=True, exist_ok=True)
                np.savez(data / folder / f"{name}.npz", data=content)
                shapes[f"{name}.npz"], starts[f"{name}.npz"] = list(content.shape), FIRST_STEP[kind]
            cls.arrays[stem] = array
        config = {
            "lower_is_better": True,
            "tuning_metric": "mae",
            "evaluation_params": {
                "lookback": 96,
                "stride": 499,
                "target_channel": TARGET,
                "covariate_channels": [0, 1, 2, 4],
            },
            "pairs": _pairs(),
            "metadata": {"delta_t": 900, "matrix_shapes": shapes, "matrix_start_index": starts},
        }
        (data / "bld.yaml").write_text(yaml.safe_dump(config))
        ids = ["set\tcolumn\tbuilding_id"] + [f"sources\t{i}\t{SOURCE_IDS[i % 4]}" for i in range(12)]
        ids += [f"targets_{e}\t{i}\t{b}" for e in ("PI", "RW") for i, b in enumerate(TARGET_IDS)]
        (data / "building_ids.txt").write_text("\n".join(ids))
        subset = {
            "source_train_ids": SOURCE_IDS[:2],
            "source_validation_ids": SOURCE_IDS[3:],
            "target_ids": ["tgt1", "tgt4"],
        }
        (data / "tuning_subset.yaml").write_text(yaml.safe_dump(subset))

    @classmethod
    def tearDownClass(cls):
        for p in cls.patchers:
            p.stop()
        cls.temp_dir.cleanup()

    def setUp(self):
        for cls in (Recorder, WeatherModel, PairwiseModel):
            cls.calls, cls.fits = [], []
        PairwiseModel.fitted = []

    def config(self, name, pair_id, **model):
        path = self.top / f"{name}.yaml"
        model = {"name": name, "validation_stride": 501, "predict_windows": 20, "predict_buildings": 2} | model
        path.write_text(yaml.safe_dump({"dataset": {"name": "bld", "pair_id": pair_id}, "model": model}))
        return path

    def quiet(self, function, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*args)

    def scores(self, root, pair_id):
        return yaml.safe_load((root / f"pair{pair_id}" / "evaluation_results.yaml").read_text())

    def test_groups(self):
        groups = wr.group_pairs("bld", list(range(12, 0, -1)))
        self.assertEqual(
            {k: sorted(v) for k, v in groups},
            {
                "zs_h1": [1, 2],
                "zs_h96": [3, 4, 5, 6],
                "fs_PI_h1": [7],
                "fs_RW_h1": [8],
                "fs_PI_h96": [9, 11],
                "fs_RW_h96": [10, 12],
            },
        )
        self.assertTrue(all(name.startswith("zs") for name, _ in groups[:2]))

    def test_pairwise_fits_and_resume(self):
        args = ["--split", "validation", "--subset", "--run-id", "pairwise"]
        root = self.quiet(wr.run_test, self.config("pairwise", 10), PairwiseModel, args)
        self.assertEqual([group.pair_ids for group, _ in PairwiseModel.fitted], [[10]])

        config = self.config("pairwise", "all")
        self.quiet(wr.run_test, config, PairwiseModel, args)
        fitted = {group.pair_ids[0]: (group, data) for group, data in PairwiseModel.fitted}
        self.assertEqual(len(PairwiseModel.fitted), 12)
        self.assertEqual(set(fitted), set(range(1, 13)))
        self.assertEqual(fitted[10][1], fitted[12][1])  # Exact and noisy use the same labeled training inputs.
        self.assertNotEqual(fitted[10][0].checkpoint_dir, fitted[12][0].checkpoint_dir)
        self.assertNotEqual(self.scores(root, 10), self.scores(root, 12))
        for pair, (group, _) in fitted.items():
            saved = yaml.safe_load((root / f"pair{pair}" / "config.yaml").read_text())["run"]
            self.assertEqual(saved["group"], group.name)
            self.assertTrue(group.name.endswith(f"_pair{pair}"))
            self.assertTrue((group.checkpoint_dir.parent / "fit.json").is_file())
        self.assertEqual(set(rescore(root, stride=998)), set(range(1, 13)))

        PairwiseModel.fitted, PairwiseModel.calls = [], []
        self.quiet(wr.run_test, config, PairwiseModel, args)
        self.assertEqual((PairwiseModel.fitted, PairwiseModel.calls), ([], []))
        saved_noisy = next((root / fitted[12][0].name).rglob("w*.npy"))
        saved_noisy.unlink()
        self.quiet(wr.run_test, config, PairwiseModel, args)
        self.assertEqual([group.pair_ids for group, _ in PairwiseModel.fitted], [[12]])
        self.assertEqual(len(PairwiseModel.calls), 1)

    def test_pairwise_shards_and_legacy_run_guard(self):
        config = self.config("pair_shards", [3, 5, 9, 11])
        args = ["--split", "validation", "--subset", "--run-id"]
        old = self.quiet(wr.run_test, config, WeatherModel, [*args, "combined"])
        before = (old / "pair3" / "config.yaml").read_bytes()
        with self.assertRaisesRegex(ValueError, "earlier combined fits.*new --run-id"):
            self.quiet(wr.run_test, config, PairwiseModel, [*args, "combined"])
        self.assertEqual(before, (old / "pair3" / "config.yaml").read_bytes())
        self.assertEqual(set(rescore(old, stride=998)), {3, 5, 9, 11})

        zero_shot = self.config("pair_shards", [3, 5])
        sharded = [*args, "sharded"]
        self.quiet(wr.run_test, zero_shot, PairwiseModel, [*sharded, "--stage", "fit"])
        self.assertEqual([group.pair_ids for group, _ in PairwiseModel.fitted], [[3], [5]])
        for shard in range(2):
            self.quiet(wr.run_test, zero_shot, PairwiseModel, [*sharded, "--stage", "predict", "--shard", f"{shard}/2"])
        few_shot = self.config("pair_shards", [9, 11])
        for shard in range(2):
            self.quiet(wr.run_test, few_shot, PairwiseModel, [*sharded, "--shard", f"{shard}/2"])
        config = self.config("pair_shards", [3, 5, 9, 11])
        root = self.quiet(wr.run_test, config, PairwiseModel, [*sharded, "--merge", "2"])
        for pair in (3, 5, 9, 11):
            self.assertEqual(self.scores(root, pair), self.scores(old, pair))
        mismatch = self.config("pair_shards", [3], predict_windows=1)
        with self.assertRaisesRegex(ValueError, "changed: model"):
            self.quiet(wr.run_test, mismatch, PairwiseModel, [*sharded, "--merge", "2"])

    def test_pairwise_tuning_and_profile(self):
        config = self.config("pair_tuning", [3, 5], batch_id="pairwise")
        results_file = Path(__file__).parent / "results_pairwise.yaml"
        self.addCleanup(results_file.unlink, missing_ok=True)
        tuned = self.quiet(wr.run_validation, config, PairwiseModel)
        self.assertEqual([group.pair_ids for group, _ in PairwiseModel.fitted], [[3], [5]])
        self.assertEqual(self.quiet(wr.run_validation, config, PairwiseModel), tuned)
        self.assertEqual(len(PairwiseModel.fitted), 2)  # Completed trials retain the error sums after cleanup.

        profile_path = self.top / "pair-profile.json"
        reports = self.quiet(wr.run_profile, config, PairwiseModel, ["--windows", "3", "--output", str(profile_path)])
        self.assertEqual([r["pair_ids"] for r in reports], [[3], [5]])
        self.assertEqual([r["predict_covariate_sets"] for r in reports], [1, 1])
        summary = json.loads(profile_path.read_text())
        self.assertEqual(summary["reports"], reports)
        self.assertEqual(summary["fit_seconds"], sum(r["fit_seconds"] for r in reports))
        for report in reports:
            path = profile_path.with_stem(f"{profile_path.stem}_{report['group']}")
            self.assertEqual(json.loads(path.read_text()), report)

    def test_persistence_mase_is_one(self):
        """Persistence has a MASE of exactly 1 on every pair, in tuning and in the full evaluation."""
        content = self.quiet(wr.run_validation, self.config("persist", "all"), Recorder)
        self.assertEqual([p["pair_id"] for p in content["pairs"]], list(range(1, 13)))
        self.assertEqual({p["metrics"]["mase"] for p in content["pairs"]}, {1.0})
        # The results file is written next to the file that called run_validation
        path = Path(__file__).parent / "results_manual.yaml"
        self.assertEqual(yaml.safe_load(path.read_text()), content)
        path.unlink()
        root = self.quiet(wr.run_test, self.config("persist", "all"), Recorder, ["--allow-test"])
        self.assertEqual({self.scores(root, p)["mase"] for p in range(1, 13)}, {1.0})
        # One fit per group and run
        self.assertEqual(len(Recorder.fits), 12)

    def test_validation_matches_evaluate_custom(self):
        content = self.quiet(wr.run_validation, self.config("weather", "all"), WeatherModel)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        for entry in content["pairs"]:
            with self.subTest(pair=entry["pair_id"]):
                _, lookback, covariates, truth = load_validation_forecast_windows(
                    "bld", entry["pair_id"], tuning_subset=True, stride=501
                )
                horizon = 1 if covariates is None else 96
                prediction = np.repeat(lookback[:, -1:, :, TARGET], horizon, axis=1)
                if covariates is not None:
                    prediction = prediction + 0.1 * covariates[..., 2]
                expected = evaluate_custom("bld", entry["pair_id"], truth, prediction, stride=501)
                for metric, value in expected.items():
                    self.assertAlmostEqual(entry["metrics"][metric], value, places=6)
        by_pair = {p["pair_id"]: p["metrics"]["mae"] for p in content["pairs"]}
        self.assertEqual(by_pair[3], by_pair[4])  # same held-out sources
        self.assertNotEqual(by_pair[3], by_pair[5])  # noisy weather
        self.assertNotEqual(by_pair[9], by_pair[10])
        self.assertEqual(WeatherModel.fits[0], ("zs_h1", [(35_039, 6, 5)]))
        self.assertIn(("fs_PI_h96", [(35_039, 6, 5), (6_144, 2, 5)]), WeatherModel.fits)

    def test_starts(self):
        """`starts` is the step of each window's first forecast row in every split, entry point and chunk."""
        seen = []

        class Timed(Recorder):
            needs_starts = True

            def predict(self, lookback, covariates, buildings, starts):
                np.testing.assert_array_equal(starts, lookback[:, -1, 0, 0].astype(int) + 1)
                assert np.issubdtype(starts.dtype, np.integer) and starts.shape == (len(lookback),)
                seen.append((self.group.name, len(starts), int(starts[0])))
                return super().predict(lookback, covariates, buildings)

        config = self.config("timed", [1, 9], predict_windows=3, predict_buildings=99)
        # Tuning: held-out sources start at step 1, the last 2,688 Oct-Dec rows at 26,208 + 6,144
        self.quiet(wr.run_validation, config, Timed)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        for name, first in (("zs_h1", 1), ("fs_PI_h96", 26_208 + 6_144)):
            starts = [s for n, _, s in seen if n == name]
            self.assertEqual(starts[:2], [first + 96, first + 96 + 3 * 501])
        # The validation split of a full run uses the Oct-Dec rows for zero-shot pairs too, at the dataset's stride
        seen.clear()
        self.quiet(wr.run_test, config, Timed, ["--split", "validation"])
        for name in ("zs_h1", "fs_PI_h96"):
            starts = [s for n, _, s in seen if n == name]
            self.assertEqual(starts[:2], [32_352 + 96, 32_352 + 96 + 3 * 499])
        # Year 2 starts at step 35,040
        seen.clear()
        self.quiet(wr.run_test, config, Timed, ["--allow-test", "--run-id", "t"])
        self.assertEqual([s for n, _, s in seen if n == "zs_h1"][:2], [35_040 + 96, 35_040 + 96 + 3 * 499])
        # Profile: slice of the tuning split
        seen.clear()
        self.quiet(wr.run_profile, config, Timed, ["--windows", "5"])
        self.assertEqual({s for n, _, s in seen if n == "zs_h1"}, {97, 97 + 501})
        self.assertEqual({s for n, _, s in seen if n == "fs_PI_h96"}, {32_448, 32_448 + 501})

    def test_year2_guard(self):
        config = self.config("guard", 1)
        for argv in (None, [], ["--split", "test"], ["--merge", "2"], ["--stage", "fit"]):
            with self.subTest(argv=argv), self.assertRaisesRegex(PermissionError, "allow-test"):
                wr.run_test(config, Recorder, argv)
        with self.assertRaisesRegex(ValueError, "subset"):
            wr.run_test(config, Recorder, ["--allow-test", "--subset"])
        with patch.object(wr, "_load_test_series", side_effect=AssertionError("read year 2")):
            self.quiet(wr.run_test, config, Recorder, ["--split", "validation"])
            self.quiet(wr.run_profile, config, Recorder, [])
            self.quiet(wr.run_validation, config, Recorder)
        (Path(__file__).parent / "results_manual.yaml").unlink()

    def test_resume(self):
        """A run that dies during prediction continues with the missing chunks only."""

        class Dies(WeatherModel):
            limit = 4

            def predict(self, lookback, covariates, buildings):
                if len(type(self).calls) == type(self).limit:
                    raise RuntimeError("preempted")
                return super().predict(lookback, covariates, buildings)

        Dies.calls, Dies.fits = [], []
        config = self.config("resume", 3)
        argv = ["--allow-test"]
        with self.assertRaisesRegex(RuntimeError, "preempted"):
            self.quiet(wr.run_test, config, Dies, argv)
        first = list(Dies.calls)
        Dies.calls, Dies.limit = [], 1000
        root = self.quiet(wr.run_test, config, Dies, argv)
        self.assertEqual(len(first), 4)
        self.assertEqual(len(first) + len(Dies.calls), 4 * 3)  # 70 windows in 4 chunks, 5 buildings in 3
        Dies.calls = []
        self.quiet(wr.run_test, config, Dies, argv)
        self.assertEqual(Dies.calls, [])
        reference = self.quiet(wr.run_test, self.config("resume", 3), Dies, [*argv, "--run-id", "once"])
        self.assertEqual(self.scores(root, 3), self.scores(reference, 3))
        # Another configuration must not reuse the chunks
        with self.assertRaisesRegex(ValueError, "changed: model"):
            self.quiet(wr.run_test, self.config("resume", 3, width=8), Dies, argv)
        self.assertEqual(self.scores(root, 3), self.scores(reference, 3))  # and must leave them in place
        self.quiet(wr.run_test, self.config("resume", 3, width=8), Dies, [*argv, "--run-id", "wider"])

    def test_changed_tuning_trial(self):
        """A tuning trial with other settings under the same batch_id is refused, and its files stay."""
        trial = self.top / "results" / "bld" / "changed" / "validation" / "manual"
        self.quiet(wr.run_validation, self.config("changed", 3), WeatherModel)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        before = {p: p.read_bytes() for p in trial.rglob("*") if p.is_file()}
        self.assertIn(trial / "zs_h96" / "checkpoint" / "state.txt", before)
        with self.assertRaisesRegex(ValueError, r"changed: model.*Nothing was deleted; use a new model.batch_id"):
            self.quiet(wr.run_validation, self.config("changed", 3, width=8), WeatherModel)
        self.assertEqual({p: p.read_bytes() for p in trial.rglob("*") if p.is_file()}, before)

    def test_delete_trial_predictions(self):
        """Only the trial's own prediction files are deleted, never a path that a config points to."""
        self.quiet(wr.run_validation, self.config("tidy", [3, 9]), WeatherModel)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        validation = self.top / "results" / "bld" / "tidy" / "validation"
        self.assertEqual(list(validation.rglob("w*_b*.npy")), [])
        self.assertTrue((validation / "manual" / "fs_PI_h96" / "checkpoint" / "state.txt").exists())
        self.assertTrue((validation / "manual" / "zs_h96" / "shard_0of1" / "errors_pair3.npz").exists())

        def make_chunk(folder):
            path = folder / "sources_exact" / "w000000-000020_b0000-0002.npy"
            path.parent.mkdir(parents=True)
            path.write_text("keep or delete")
            return path

        config = yaml.safe_load(self.config("tidy", [3]).read_text())
        # Another file in a predictions folder is left alone
        own = make_chunk(validation / "t1" / "zs_h96" / "shard_0of1" / "predictions")
        foreign = own.with_name("notes.txt")
        foreign.write_text("mine")
        wr._delete_trial_predictions(wr._tuning_task(config, Recorder, validation / "t1"), "zs_h96")
        self.assertEqual((own.exists(), foreign.exists()), (False, True))

        # A folder outside of the trial, given directly or through a link
        outside = make_chunk(self.top / "elsewhere" / "t2" / "zs_h96" / "shard_0of1" / "predictions")
        (validation / "t3").symlink_to(self.top / "elsewhere" / "t2")
        for root in (self.top / "elsewhere" / "t2", validation / "t3", validation / ".." / ".." / "elsewhere"):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "not in the folder"):
                wr._delete_trial_predictions(wr._tuning_task(config, Recorder, root), "zs_h96")
        # A full run keeps its predictions
        task = wr._tuning_task(config, Recorder, validation / "t1")
        task.split = "validation"
        with self.assertRaisesRegex(ValueError, "Only tuning trials"):
            wr._delete_trial_predictions(task, "zs_h96")
        self.assertTrue(outside.exists())

        # Names from a config cannot lead out of the results folder
        for name in ("../elsewhere", "/tmp", "..", "a/b", ""):
            for settings in ({"name": name}, {"batch_id": name}):
                path = self.config("tidy", [3])
                config = yaml.safe_load(path.read_text())
                config["model"] |= settings
                path.write_text(yaml.safe_dump(config))
                with self.subTest(**settings), self.assertRaisesRegex(ValueError, "folder name"):
                    wr.run_validation(path, Recorder)
            if name:
                with self.subTest(run_id=name), self.assertRaisesRegex(ValueError, "folder name"):
                    wr.run_test(self.config("tidy", [3]), Recorder, ["--split", "validation", "--run-id", name])

    def test_delete_trial_weights(self):
        """Only files with weights are deleted, only in the given trial, and nothing outside of its folder."""
        validation = self.top / "results" / "bld" / "net" / "validation"

        def make_trial(folder):
            checkpoint = folder / "zs_h96" / "checkpoint"
            checkpoint.mkdir(parents=True)
            for name in (*weights, *others):
                (checkpoint / name).write_text("content")
            (folder / "zs_h96" / "fit.json").write_text("{}")
            return checkpoint

        weights = ["pretrained.pt", "pretrain_state.pt", "finetuned.pt", "finetune_state_part0of3.pt"]
        weights += ["finetuned_part10of12.pt", "pretrained.pt.tmp123"]
        others = ["fit_log.json", "other.pt", "pretrained.pt.backup", "my_pretrained.pt"]
        mine, neighbour = make_trial(validation / "t1"), make_trial(validation / "t10")
        wr.delete_trial_weights("bld", "net", "t1")
        self.assertEqual(sorted(p.name for p in mine.iterdir()), sorted(others))
        self.assertTrue((validation / "t1" / "zs_h96" / "fit.json").exists())
        self.assertEqual(len(list(neighbour.iterdir())), len(weights) + len(others))
        wr.delete_trial_weights("bld", "net", "t1")  # again, after an interruption
        wr.delete_trial_weights("bld", "net", "unknown")

        outside = make_trial(self.top / "elsewhere" / "t4")
        (validation / "t2").symlink_to(self.top / "elsewhere" / "t4")
        (validation / "t3").mkdir()
        (validation / "t3" / "zs_h96").symlink_to(self.top / "elsewhere" / "t4" / "zs_h96")
        for name in ("t2", "t3"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "not in the folder"):
                wr.delete_trial_weights("bld", "net", name)
        for name in ("../elsewhere", "..", "", "/tmp"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "folder name"):
                wr.delete_trial_weights("bld", "net", name)
        self.assertEqual(len(list(outside.iterdir())), len(weights) + len(others))

    def test_forecasts_due(self):
        """During `fit`, a trial's control knows how many forecasts will follow."""
        seen = []

        class Counting(WeatherModel):
            def fit(self, train_data):
                seen.append(trial_control.current().n_forecasts)
                super().fit(train_data)

        with trial_control.activate(trial_control.TrialControl()):
            self.quiet(wr.run_validation, self.config("count", 3), Counting)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        self.assertEqual(seen, [sum(shape[0] * shape[2] for _, shape, _ in Counting.calls)])

    def test_shards(self):
        """Shards predict disjoint buildings; merging them gives the scores of an unsharded run."""
        config = self.config("shards", [3, 5, 9])
        whole = self.quiet(wr.run_test, config, WeatherModel, ["--allow-test", "--run-id", "whole"])
        WeatherModel.fits = []
        base = ["--allow-test", "--run-id", "sharded"]
        with self.assertRaisesRegex(RuntimeError, "finished fit"):
            self.quiet(wr.run_test, config, WeatherModel, [*base, "--stage", "predict"])
        for i in range(3):
            with self.assertRaises(FileNotFoundError):
                self.quiet(wr.run_test, config, WeatherModel, [*base, "--merge", "3"])
            root = self.quiet(wr.run_test, config, WeatherModel, [*base, "--shard", f"{i}/3"])
        self.quiet(wr.run_test, config, WeatherModel, [*base, "--merge", "3"])
        for pair_id in (3, 5, 9):
            for metric, value in self.scores(whole, pair_id).items():
                self.assertAlmostEqual(self.scores(root, pair_id)[metric], value, places=10)
            self.assertEqual(
                (root / f"pair{pair_id}" / "per_building.csv").read_text(),
                (whole / f"pair{pair_id}" / "per_building.csv").read_text(),
            )
        # Few-shot models are fitted to the shard's own targets, zero-shot models to all sources
        shapes = [s for n, s in WeatherModel.fits if n == "fs_PI_h96"]
        self.assertEqual([s[1] for s in shapes], [(8_832, 2, 5), (8_832, 2, 5), (8_832, 1, 5)])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            wr.run_test(config, WeatherModel, [*base, "--shard", "3/3"])

    def test_setting_independent(self):
        class Foundation(WeatherModel):
            setting_independent = True

        Foundation.calls, Foundation.fits = [], []
        root = self.quiet(wr.run_test, self.config("foundation", [3, 9, 11]), Foundation, ["--allow-test"])
        self.assertEqual({name for name, _ in Foundation.fits}, {"zs_h96"})
        self.assertEqual(self.scores(root, 3), self.scores(root, 9))
        self.assertNotEqual(self.scores(root, 9), self.scores(root, 11))
        config = yaml.safe_load((root / "pair11" / "config.yaml").read_text())
        self.assertEqual(config["run"]["scores_copied_from_pair"], 5)
        content = self.quiet(wr.run_validation, self.config("foundation", [3, 9]), Foundation)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        self.assertEqual(content["pairs"][0]["metrics"], content["pairs"][1]["metrics"])

    def test_zero_shot_dir(self):
        """Few-shot groups get the checkpoint of the matching zero-shot group: same run, or best tuning trial."""
        found = {}

        class Chained(Recorder):
            def fit(self, train_data):
                found[self.group.name] = self.group.zero_shot_dir
                super().fit(train_data)

        root = self.quiet(wr.run_test, self.config("chain", [3, 7, 9]), Chained, ["--allow-test"])
        self.assertIsNone(found["zs_h96"])
        self.assertEqual(found["fs_PI_h96"], root / "zs_h96" / "checkpoint")
        self.assertIsNone(found["fs_PI_h1"])  # no horizon-1 zero-shot model in this run
        self.quiet(wr.run_validation, self.config("chain", [3], batch_id="best"), Chained)
        (Path(__file__).parent / "results_best.yaml").unlink()
        tuned = wr.tuned_config_path("bld", "chain", "zs_h96")
        tuned.parent.mkdir(parents=True)
        tuned.write_text(yaml.safe_dump({"tuning": {"batch_id": "best"}}))
        self.quiet(wr.run_validation, self.config("chain", [9]), Chained)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        expected = self.top / "results" / "bld" / "chain" / "validation" / "best" / "zs_h96" / "checkpoint"
        self.assertEqual(found["fs_PI_h96"], expected)
        self.assertEqual((expected / "state.txt").read_text(), "zs_h96")

    def test_pair_fits_use_matching_checkpoint_and_clean_tuning_weather(self):
        found = {}
        source_columns = []

        class Chained(WeatherModel):
            fit_each_pair = True
            needs_zero_shot_checkpoint = True

            def fit(self, train_data):
                found[self.group.name] = self.group.zero_shot_dir
                if self.group.few_shot:
                    source_columns.append(train_data[0].shape[1])
                super().fit(train_data)

        config = self.config("paired_chain", [3, 5, 9, 11], test_stride=499)
        root = self.quiet(wr.run_test, config, Chained, ["--split", "validation", "--subset"])
        self.assertEqual(found["fs_PI_h96_pair9"], root / "zs_h96_pair3" / "checkpoint")
        self.assertEqual(found["fs_PI_h96_pair11"], root / "zs_h96_pair5" / "checkpoint")
        self.assertNotEqual(self.scores(root, 9), self.scores(root, 11))

        self.quiet(wr.run_validation, self.config("paired_chain", [3, 5], batch_id="best"), Chained)
        (Path(__file__).parent / "results_best.yaml").unlink()
        for pair in (3, 5):
            tuned = wr.tuned_config_path("bld", "paired_chain", f"zs_h96_pair{pair}")
            tuned.parent.mkdir(parents=True, exist_ok=True)
            tuned.write_text(yaml.safe_dump({"tuning": {"batch_id": "best"}}))
        tuned_scores = self.quiet(wr.run_validation, self.config("paired_chain", [9, 11]), Chained)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        self.assertEqual(tuned_scores["pairs"][0]["metrics"], tuned_scores["pairs"][1]["metrics"])
        for pair, twin in ((9, 3), (11, 5)):
            expected = root.parent / "validation" / "best" / f"zs_h96_pair{twin}" / "checkpoint"
            self.assertEqual(found[f"fs_PI_h96_pair{pair}"], expected)
        profile = self.config("paired_chain", [11])
        self.quiet(wr.run_profile, profile, Chained, ["--sources", "2", "--windows", "1"])
        self.assertEqual(source_columns[-1], 6)

    def test_tuned_on_one_pair(self):
        """Settings and checkpoints tuned on one pair of a group serve a full run on all pairs of the group."""
        found = []

        class Chained(WeatherModel):
            def fit(self, train_data):
                found.append((self.group.name, self.group.pair_ids, self.group.zero_shot_dir))
                super().fit(train_data)

        Chained.calls, Chained.fits = [], []
        self.quiet(wr.run_validation, self.config("one", [3], batch_id="best", width=8), Chained)
        (Path(__file__).parent / "results_best.yaml").unlink()
        checkpoint = self.top / "results" / "bld" / "one" / "validation" / "best" / "zs_h96" / "checkpoint"
        # Zero-shot and few-shot groups in one run, with the tuned settings and all pairs
        config = self.config("one", [3, 4, 5, 6, 9, 11], width=8)
        for argv in (["--split", "validation"], ["--allow-test"]):
            found.clear()
            root = self.quiet(wr.run_test, config, Chained, argv)
            self.assertEqual(
                found, [("zs_h96", [3, 4, 5, 6], None), ("fs_PI_h96", [9, 11], root / "zs_h96" / "checkpoint")]
            )
            self.assertEqual({p.name for p in root.glob("pair*")}, {f"pair{p}" for p in (3, 4, 5, 6, 9, 11)})
        # A few-shot run on its own can be pointed to the checkpoint of the tuning trial
        found.clear()
        config = self.config("one", [9, 11], width=8, zero_shot_checkpoint_dir=str(checkpoint))
        self.quiet(wr.run_test, config, Chained, ["--split", "validation", "--run-id", "alone"])
        self.assertEqual(found, [("fs_PI_h96", [9, 11], checkpoint)])
        # Adding pairs of the group to an existing run is no conflict and repeats no prediction
        argv = ["--split", "validation", "--run-id", "grow"]
        self.quiet(wr.run_test, self.config("one", [3], width=8), Chained, argv)
        first = len(Chained.calls)
        self.quiet(wr.run_test, self.config("one", [3, 5], width=8), Chained, argv)
        with_noise = len(Chained.calls) - first
        self.quiet(wr.run_test, self.config("one", [3, 5], width=8), Chained, argv)
        self.assertEqual(len(Chained.calls), first + with_noise)
        self.assertEqual({p.name for p in (root.parent / "grow").glob("pair*")}, {"pair3", "pair5"})

    def test_shares_context(self):
        """Pairs with the same lookback share one call of predict; chunks, resume and shards work as before."""

        class Shares(WeatherModel):
            shares_context = True
            needs_starts = True
            counts: ClassVar[list] = []
            limit = 1000

            def predict(self, lookback, covariates, buildings, starts):
                counts = type(self).counts
                if len(counts) == type(self).limit:
                    raise RuntimeError("preempted")
                counts.append(len(covariates) if isinstance(covariates, list) else 0)
                if not isinstance(covariates, list):
                    return super().predict(lookback, covariates, buildings)
                return [super(Shares, self).predict(lookback, c, buildings) for c in covariates]

        argv = ["--allow-test", "--run-id"]
        pairs = [1, 3, 4, 5, 6, 10, 12]
        reference = self.quiet(wr.run_test, self.config("plain", pairs), WeatherModel, [*argv, "r"])

        def check(root, pair_ids):
            for pair_id in pair_ids:
                self.assertEqual(self.scores(root, pair_id), self.scores(reference, pair_id))

        # Per context: 4 window chunks x 3 building chunks. PI and RW targets have different lookbacks, so zs_h96
        # makes two shared calls per chunk; horizon 1 has no covariates and is called as usual
        root = self.quiet(wr.run_test, self.config("shares", pairs), Shares, [*argv, "all"])
        self.assertEqual(Shares.counts, [0] * 12 + [2] * 24 + [2] * 12)
        check(root, pairs)
        self.assertNotEqual(self.scores(root, 10), self.scores(root, 12))

        # Only one pair of the group requested first: the other one is then predicted alone
        Shares.counts = []
        self.quiet(wr.run_test, self.config("shares", [10]), Shares, [*argv, "one"])
        root = self.quiet(wr.run_test, self.config("shares", [10, 12]), Shares, [*argv, "one"])
        self.assertEqual(Shares.counts, [0] * 24)
        check(root, [10, 12])

        # Interrupted run in which one pair's chunk was saved and the other's was not
        Shares.counts, Shares.limit = [], 5
        with self.assertRaisesRegex(RuntimeError, "preempted"):
            self.quiet(wr.run_test, self.config("shares", [10, 12]), Shares, [*argv, "cut"])
        saved = sorted((root.parent / "cut").rglob("targets_RW_noisy/*.npy"))
        self.assertEqual(len(saved), 5)
        saved[0].unlink()
        Shares.counts, Shares.limit = [], 1000
        root = self.quiet(wr.run_test, self.config("shares", [10, 12]), Shares, [*argv, "cut"])
        self.assertEqual(sorted(Shares.counts), [0] + [2] * 7)
        check(root, [10, 12])

        # Shards, tuning and profile
        for i in range(2):
            self.quiet(wr.run_test, self.config("shares", [10, 12]), Shares, [*argv, "s", "--shard", f"{i}/2"])
        root = self.quiet(wr.run_test, self.config("shares", [10, 12]), Shares, [*argv, "s", "--merge", "2"])
        for pair_id in (10, 12):
            for metric, value in self.scores(reference, pair_id).items():
                self.assertAlmostEqual(self.scores(root, pair_id)[metric], value, places=10)
        tuned = self.quiet(wr.run_validation, self.config("shares", [3, 5, 10, 12]), Shares)
        plain = self.quiet(wr.run_validation, self.config("plain", [3, 5, 10, 12]), WeatherModel)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        self.assertEqual(tuned["pairs"], plain["pairs"])
        (report,) = self.quiet(wr.run_profile, self.config("shares", [10, 12]), Shares)
        self.assertEqual((report["predict_covariate_sets"], report["max_difference_when_rebatched_K"]), (2, 0.0))

        class NotAList(Shares):
            def predict(self, lookback, covariates, buildings, starts):
                return super().predict(lookback, covariates, buildings, starts)[0]

        with self.assertRaisesRegex(ValueError, "list of 2 forecasts"):
            self.quiet(wr.run_validation, self.config("shares", [10, 12], batch_id="bad"), NotAList)

    def test_test_stride(self):
        """A model with test_stride forecasts every k-th window of the others, with all runner features."""

        class Slow(WeatherModel):
            shares_context = True
            needs_starts = True
            seen: ClassVar[list] = []
            limit = 1000

            def predict(self, lookback, covariates, buildings, starts):
                if len(type(self).seen) == type(self).limit:
                    raise RuntimeError("preempted")
                np.testing.assert_array_equal(starts, lookback[:, -1, 0, 0].astype(int) + 1)
                type(self).seen.append(starts)
                if not isinstance(covariates, list):
                    return super().predict(lookback, covariates, buildings)
                return [super(Slow, self).predict(lookback, c, buildings) for c in covariates]

        pairs = [1, 3, 5, 10, 12]
        fine, slow = self.config("fine", pairs), self.config("slow", pairs, test_stride=3 * 499)
        for split, first_step, n_windows in (("test", 35_040, 24), ("validation", 32_352, 2)):
            argv = ["--allow-test", "--split", split, "--run-id"]
            fine_dir = self.quiet(wr.run_test, fine, WeatherModel, [*argv, f"{split}_fine"])
            Slow.seen, Slow.limit = [], 1000
            whole = self.quiet(wr.run_test, slow, Slow, [*argv, f"{split}_whole"])
            starts = np.unique(np.concatenate(Slow.seen))
            np.testing.assert_array_equal(starts[:2], [first_step + 96, first_step + 96 + 1497])
            self.assertEqual(len(starts), n_windows)

            # Interrupted in one shard, resumed, then merged
            sharded = [*argv, f"{split}_sharded"]
            Slow.seen, Slow.limit = [], 3
            with self.assertRaisesRegex(RuntimeError, "preempted"):
                self.quiet(wr.run_test, slow, Slow, [*sharded, "--shard", "0/2"])
            Slow.limit = 1000
            for shard in ("0/2", "1/2"):
                self.quiet(wr.run_test, slow, Slow, [*sharded, "--shard", shard])
            sharded_dir = self.quiet(wr.run_test, slow, Slow, [*sharded, "--merge", "2"])

            # The other model's saved predictions, scored on the same windows, give the same scores
            rescored = rescore(fine_dir, 1497, allow_test=split == "test")
            again = rescore(sharded_dir, 1497, allow_test=split == "test")
            for pair_id in pairs:
                with self.subTest(split=split, pair=pair_id):
                    expected = self.scores(whole, pair_id)
                    self.assertNotEqual(expected, self.scores(fine_dir, pair_id))
                    for metric, value in expected.items():
                        self.assertAlmostEqual(rescored[pair_id][metric], value, places=10)
                        self.assertAlmostEqual(self.scores(sharded_dir, pair_id)[metric], value, places=10)
                        self.assertAlmostEqual(again[pair_id][metric], value, places=10)
                    saved = fine_dir / f"pair{pair_id}"
                    path = saved / "evaluation_results_stride1497.yaml"
                    self.assertEqual(yaml.safe_load(path.read_text()), rescored[pair_id])
                    self.assertEqual(
                        (saved / "per_building_stride1497.csv").read_text(),
                        (whole / f"pair{pair_id}" / "per_building.csv").read_text(),
                    )

        # Tuning and the dataset's own stride are not affected
        with self.assertRaisesRegex(ValueError, "multiple of the dataset's stride 499"):
            wr.run_test(self.config("bad", [1], test_stride=500), WeatherModel, ["--split", "validation"])
        Slow.seen = []
        self.quiet(wr.run_validation, self.config("slow", [1], test_stride=1497), Slow)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        self.assertEqual(np.unique(np.diff(np.concatenate(Slow.seen[:2])))[0], 501)

    def test_rescore_persistence(self):
        """Persistence keeps a MASE of exactly 1 on every stride, in sharded runs and for copied scores."""

        class Independent(Recorder):
            setting_independent = True

        config = self.config("rescore", [1, 3, 5, 7, 9, 11])
        argv = ["--allow-test", "--run-id", "r"]
        for i in range(2):
            self.quiet(wr.run_test, config, Independent, [*argv, "--shard", f"{i}/2"])
        run_dir = self.quiet(wr.run_test, config, Independent, [*argv, "--merge", "2"])
        for stride in (499, 998, 499 * 40):  # 40 windows apart: more than one chunk of 20 windows
            scores = rescore(run_dir, stride, allow_test=True)
            self.assertEqual(list(scores), [1, 3, 5, 7, 9, 11])
            self.assertEqual({s["mase"] for s in scores.values()}, {1.0})
        self.assertEqual(rescore(run_dir, 499, allow_test=True)[9], self.scores(run_dir, 9))

    def test_rescore_failures(self):
        """Year 2 needs allow_test; wrong strides, unmerged runs and changed data are refused."""
        config = self.config("refuse", [3])
        run_dir = self.quiet(wr.run_test, config, Recorder, ["--allow-test"])
        with patch("ctf4science.windowed_runner._load_test_series", side_effect=AssertionError("read year 2")):
            with self.assertRaisesRegex(PermissionError, "allow-test"):
                rescore(run_dir, 998)
            with self.assertRaisesRegex(PermissionError, "allow-test"):
                rescore_main([str(run_dir), "--stride", "998"])
            validation_dir = self.quiet(wr.run_test, config, Recorder, ["--split", "validation"])
            self.quiet(rescore_main, [str(validation_dir), "--stride", "998"])
        for stride in (0, 500, -499):
            with self.subTest(stride=stride), self.assertRaisesRegex(ValueError, "not a multiple"):
                rescore(run_dir, stride, allow_test=True)
        unmerged = self.quiet(wr.run_test, config, Recorder, ["--allow-test", "--run-id", "u", "--shard", "0/2"])
        with self.assertRaises(FileNotFoundError):
            rescore(unmerged, 998, allow_test=True)
        path = run_dir / "zs_h96" / "fingerprint.json"
        fingerprint = json.loads(path.read_text())
        fingerprint["files"]["test/targets_PI_year2.npz"][1] += 1
        path.write_text(json.dumps(fingerprint))
        with self.assertRaisesRegex(ValueError, "data files have changed"):
            rescore(run_dir, 998, allow_test=True)

    def test_bad_predictions(self):
        class WrongShape(Recorder):
            def predict(self, lookback, covariates, buildings):
                return super().predict(lookback, covariates, buildings)[:, 0]

        class Diverges(Recorder):
            def predict(self, lookback, covariates, buildings):
                prediction = super().predict(lookback, covariates, buildings)
                prediction[0] = np.nan
                return prediction

        with self.assertRaisesRegex(ValueError, "returned shape"):
            self.quiet(wr.run_validation, self.config("shape", 1), WrongShape)
        content = self.quiet(wr.run_validation, self.config("nan", 1), Diverges)
        (Path(__file__).parent / "results_manual.yaml").unlink()
        self.assertEqual(content["pairs"][0]["metrics"], {"mae": 100.0, "rmse": 100.0, "mase": 100.0})

    def test_profile(self):
        reports = self.quiet(wr.run_profile, self.config("prof", [3, 5, 9]), WeatherModel, ["--sources", "3"])
        self.assertEqual([r["group"] for r in reports], ["zs_h96", "fs_PI_h96"])
        self.assertEqual(reports[0]["train_shapes"], [[35_039, 3, 5]])
        self.assertEqual(reports[0]["max_difference_when_rebatched_K"], 0.0)
        path = self.top / "results" / "bld" / "prof" / "profile" / "zs_h96.json"
        self.assertEqual(json.loads(path.read_text()), reports[0])
        estimate = reports[0]["estimated_test_predict_seconds"]
        self.assertAlmostEqual(estimate["stride_1"] / estimate["stride_7"], 34_849 / 4_979, places=6)


if __name__ == "__main__":
    unittest.main()
