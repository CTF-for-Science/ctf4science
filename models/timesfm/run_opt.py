"""Score TimesFM-3 on the tuning split: python run_opt.py <config>.yaml."""

import sys

from timesfm3_buildings import TimesFMModel

from ctf4science.windowed_runner import run_validation


def main(config_path: str) -> None:
    """Run one trial; the tuner reads results_<batch_id>.yaml next to this file."""
    run_validation(config_path, TimesFMModel)


if __name__ == "__main__":
    main(sys.argv[1])
