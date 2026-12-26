"""Time TimesFM-3: python run_profile.py config/<file>.yaml [runner options]."""

import sys

from timesfm3_buildings import TimesFMModel

from ctf4science.windowed_runner import run_profile

if __name__ == "__main__":
    run_profile(sys.argv[1], TimesFMModel)
