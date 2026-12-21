import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from ctf4science import windowed_runner as wr
from ctf4science.data_module import load_validation_forecast_windows
from ctf4science.eval_module import evaluate_custom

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

    calls: list = []
    fits: list = []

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
        for cls in (Recorder, WeatherModel):
            cls.calls, cls.fits = [], []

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
        self.quiet(wr.run_test, self.config("resume", 3, width=8), Dies, [*argv, "--restart"])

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
            counts: list = []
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
