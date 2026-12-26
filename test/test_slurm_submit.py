"""Tests of scripts/slurm that submit nothing."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "slurm"))

import yaml
from status import tune_score
from submit import GROUPS, Submission, apply_tuned, build_parser, load_resources, minutes, model_config_path, select


def test_full_run_takes_model_settings_from_tuning():
    settings = apply_tuned({"hidden_size": 32}, {"hidden_size": 128, "learning_rate": 0.001}, [])
    assert settings == {"hidden_size": 128, "learning_rate": 0.001}


def test_full_run_keeps_its_own_run_settings():
    settings = apply_tuned({"predict_buildings": 1}, {"predict_buildings": 16, "n_estimators": 8}, [])
    assert settings == {"predict_buildings": 1, "n_estimators": 8}


def test_command_line_values_win_over_tuned_ones():
    settings = apply_tuned({"n_estimators": 1}, {"n_estimators": 8}, ["n_estimators"])
    assert settings == {"n_estimators": 1}


def test_tuned_weight_decay_and_layers_reach_the_full_run():
    tuned = {"num_layers": 4, "weight_decay": 0.05, "windows_per_pass": 1024}
    settings = apply_tuned({"num_layers": 1, "weight_decay": 0.01, "max_steps": 40000}, tuned, [])
    assert settings == {"num_layers": 4, "weight_decay": 0.05, "windows_per_pass": 1024, "max_steps": 40000}


def test_every_tuned_model_gets_the_same_time():
    models = load_resources()["models"]
    for name in ("arx", "sindyc", "lstm", "transformer", "tide"):
        tune = load_resources()["defaults"]["tune"] | models[name]["tune"]
        assert minutes(tune["time"]) == 240
        assert tune.get("gpus", 0) == (0 if name in ("arx", "sindyc") else 2)


def test_both_tabpfn_variants_are_selectable_when_initialized():
    settings = load_resources()
    if not (Path(__file__).parents[1] / "models/ctftabpfn/run.py").exists():
        # Main repositories checked out without Git submodules have no model presets.
        return
    for model, variant in (("tabpfn", "TabPFN-Direct"), ("tabpfn-ts", "TabPFN-TS")):
        for mode, directory in (("full", "config"), ("tune", "tuning_config"), ("profile", "config")):
            expected = []
            for group in GROUPS:
                full_preset = model_config_path(settings, model, "config", group)
                pairs = yaml.safe_load(full_preset.read_text())["dataset"]["pair_id"]
                expected.extend((model, f"{group}_pair{pair}") for pair in pairs)
            assert select(settings, [model], mode) == expected
            preset = model_config_path(settings, model, directory, "zs_h96")
            assert yaml.safe_load(preset.read_text())["model"]["name"] == variant


def test_each_task_has_its_own_tuning_job_and_matching_source_dependency(monkeypatch, tmp_path):
    folder = Path(__file__).parents[1] / "models/generalized_lstm"
    monkeypatch.setattr(Submission, "_folder", lambda self, model, script: folder)
    monkeypatch.setattr("submit.tuned_path", lambda model, group: tmp_path / model / f"{group}.yaml")
    args = build_parser().parse_args(["tune", "lstm:zs_h96,fs_PI_h96", "--dry-run"])
    submission = Submission(args)
    jobs = {job.group: job for job in submission.jobs}
    assert set(jobs) == {f"zs_h96_pair{i}" for i in (3, 4, 5, 6)} | {"fs_PI_h96_pair9", "fs_PI_h96_pair11"}
    assert jobs["fs_PI_h96_pair9"].after == [jobs["zs_h96_pair3"]]
    assert jobs["fs_PI_h96_pair11"].after == [jobs["zs_h96_pair5"]]
    assert [config["dataset"]["pair_id"] for config in submission.files.values()] == [[3], [4], [5], [6], [9], [11]]

    args = build_parser().parse_args(["full", "lstm:zs_h96_pair5,fs_PI_h96_pair11", "--rehearse", "--dry-run"])
    submission = Submission(args)
    fit = next(job for job in submission.jobs if job.stage == "fit")
    few_shot = next(job for job in submission.jobs if job.stage == "fit+predict")
    assert fit.group == "zs_h96_pair5"
    assert few_shot.group == "fs_PI_h96_pair11"
    assert few_shot.after == [fit]


def test_status_of_a_running_search(tmp_path):
    job = {"best": str(tmp_path / "best.yaml"), "tune_dir": str(tmp_path)}
    assert tune_score(job, False) == ""
    assert tune_score(job, True) == "no result"
    outcomes = [("completed", 0.3), ("completed", 0.2), ("stopped_early", None), ("failed", 100.0)]
    (tmp_path / "trials").mkdir()
    for i, (outcome, score) in enumerate(outcomes):
        record = {"outcome": outcome, "result": {"score": score}}
        (tmp_path / "trials" / f"{i}.json").write_text(json.dumps(record))
    expected = "best so far 0.2000 (2 completed, 1 stopped early, 0 out of time, 1 failed)"
    assert tune_score(job, False) == expected


def test_status_of_a_finished_search(tmp_path):
    best = tmp_path / "best.yaml"
    tuning = {"score": 0.1, "trials_succeeded": 30, "trials_failed": 1}  # as in the first round
    best.write_text(yaml.safe_dump({"tuning": tuning}))
    job = {"best": str(best)}
    assert tune_score(job, True) == "best 0.1000 (30 completed, 0 stopped early, 0 out of time, 1 failed)"
    tuning |= {"trials_stopped_early": 5, "trials_out_of_time": 2, "gpu_hours": 7.52}
    best.write_text(yaml.safe_dump({"tuning": tuning}))
    assert (
        tune_score(job, True) == "best 0.1000 (30 completed, 5 stopped early, 2 out of time, 1 failed, 7.5 GPU-hours)"
    )
