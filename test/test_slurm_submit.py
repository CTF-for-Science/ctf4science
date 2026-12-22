"""Tests of scripts/slurm/submit.py that submit nothing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "slurm"))

from submit import apply_tuned


def test_full_run_takes_model_settings_from_tuning():
    settings = apply_tuned({"hidden_size": 32}, {"hidden_size": 128, "learning_rate": 0.001}, [])
    assert settings == {"hidden_size": 128, "learning_rate": 0.001}


def test_full_run_keeps_its_own_run_settings():
    settings = apply_tuned({"predict_buildings": 1}, {"predict_buildings": 16, "n_estimators": 8}, [])
    assert settings == {"predict_buildings": 1, "n_estimators": 8}


def test_command_line_values_win_over_tuned_ones():
    settings = apply_tuned({"n_estimators": 1}, {"n_estimators": 8}, ["n_estimators"])
    assert settings == {"n_estimators": 1}
