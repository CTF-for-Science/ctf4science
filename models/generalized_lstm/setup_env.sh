#!/bin/bash
# Build the shared deep-learning environment for the buildings dataset in ./.venv.
# generalized_lstm, generalized_transformer and tide have identical requirements, so the
# other two folders link to this .venv (a torch install is about 5 GB and 20k files).
# Run inside a Slurm job, from this folder:  sbatch setup_env.sh
#SBATCH --job-name=ctfb-env-dl
#SBATCH --account=amath
#SBATCH --partition=gpu-l40s
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=setup_env.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-$$" UV_CONCURRENT_DOWNLOADS=4 UV_LINK_MODE=copy
trap 'rm -rf "$UV_CACHE_DIR"' EXIT
uv venv --clear --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e ../..
.venv/bin/python -c "import torch, ray, optuna; print('torch', torch.__version__, torch.version.cuda, 'ray', ray.__version__, 'optuna', optuna.__version__)"
