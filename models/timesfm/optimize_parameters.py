"""Score frozen TimesFM-3: python optimize_parameters.py tuning_config/<file>.yaml."""

from ctf4science.tune_module import ModelTuner

if __name__ == "__main__":
    ModelTuner.run_from_cli(description="Score pretrained TimesFM-3 as one fixed trial")
