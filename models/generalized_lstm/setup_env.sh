#!/bin/bash
# Build the shared deep-learning environment for the buildings dataset in ./.venv.
# generalized_lstm, generalized_transformer and tide have identical requirements, so the
# other two folders link to this .venv (a torch install is about 5 GB and 20k files).
# Run inside a Slurm job, from this folder:  sbatch setup_env.sh
# It stops if .venv already exists, so that it never replaces a working environment.
#SBATCH --job-name=ctfb-env-dl
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=setup_env.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
if [ -e .venv ]; then
    echo ".venv already exists; move it away first to rebuild it" >&2
    exit 1
fi
export UV_NO_CACHE=1 UV_CONCURRENT_DOWNLOADS=4
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e ../..
.venv/bin/python -c "import torch, ray, optuna; print('torch', torch.__version__)"
