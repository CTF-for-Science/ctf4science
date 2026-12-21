"""Score one hyperparameter setting on the tuning split. Called by optimize_parameters.py."""

import sys

from generalized_transformer import GeneralizedTransformer

from ctf4science.windowed_runner import run_validation


def main(config_path: str) -> None:
    """Run one trial; the tuner reads results_<batch_id>.yaml next to this file."""
    run_validation(config_path, GeneralizedTransformer)


if __name__ == "__main__":
    main(sys.argv[1])
