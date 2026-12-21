#!/bin/bash
# The generalized LSTM, Transformer and TiDE have identical requirements, so this folder links to
# the environment of the LSTM. Build that one first (sbatch setup_env.sh in ../generalized_lstm).
set -euo pipefail
cd "$(dirname "$0")"
test -x ../generalized_lstm/.venv/bin/python || { echo "build ../generalized_lstm/.venv first" >&2; exit 1; }
ln -sfn ../generalized_lstm/.venv .venv
