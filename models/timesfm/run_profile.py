"""Time TimesFM-2.5 on a slice of the tuning split: python run_profile.py config/<file>.yaml [runner options]"""

import sys

from timesfm25 import TimesFMModel

from ctf4science.windowed_runner import run_profile

if __name__ == "__main__":
    run_profile(sys.argv[1], TimesFMModel)
