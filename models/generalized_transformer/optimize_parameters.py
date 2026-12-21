"""Tune GeneralizedTransformer on one fit group: python optimize_parameters.py tuning_config/<file>.yaml"""

from ctf4science.tune_module import ModelTuner

if __name__ == "__main__":
    ModelTuner.run_from_cli(description="Run hyperparameter tuning for GeneralizedTransformer")
