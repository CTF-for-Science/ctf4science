"""Evaluate frozen TimesFM-3: python run.py config/<file>.yaml [runner options]."""

import sys

from timesfm3_buildings import TimesFMModel

from ctf4science.windowed_runner import run_test

if __name__ == "__main__":
    run_test(sys.argv[1], TimesFMModel)
