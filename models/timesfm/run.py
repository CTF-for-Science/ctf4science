"""Evaluate TimesFM-2.5 (pretrained) on the pairs of one config: python run.py config/<file>.yaml [runner options]"""

import sys

from timesfm25 import TimesFMModel

from ctf4science.windowed_runner import run_test

if __name__ == "__main__":
    run_test(sys.argv[1], TimesFMModel)
