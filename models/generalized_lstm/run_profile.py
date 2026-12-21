"""Time fit and predict on a slice of the tuning split. See the README for the options."""

import sys

from generalized_lstm import GeneralizedLSTM

from ctf4science.windowed_runner import run_profile

if __name__ == "__main__":
    run_profile(sys.argv[1], GeneralizedLSTM)
