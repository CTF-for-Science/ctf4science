"""Run the single fixed trial of TimesFM-2.5 through the tuner: python optimize_parameters.py tuning_config/<file>.yaml"""

from ctf4science.tune_module import ModelTuner

if __name__ == "__main__":
    ModelTuner.run_from_cli(description="Score pretrained TimesFM-2.5 as one fixed trial")
