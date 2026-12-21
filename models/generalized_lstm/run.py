"""Fit GeneralizedLSTM on one group of tasks and evaluate it. See the README for the options."""

import sys

from generalized_lstm import GeneralizedLSTM

from ctf4science.windowed_runner import run_test

if __name__ == "__main__":
    run_test(sys.argv[1], GeneralizedLSTM)
