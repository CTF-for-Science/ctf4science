#!/bin/bash
# Build the TimesFM-2.5 environment for the buildings dataset in ./.venv and fetch the pinned weights if missing.
# Run it inside a Slurm job, from this folder:  sbatch setup_env.sh
#SBATCH --job-name=ctfb-timesfm-env
#SBATCH --account=amath
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=setup_env.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-$$" UV_CONCURRENT_DOWNLOADS=4 UV_LINK_MODE=copy
trap 'rm -rf "$UV_CACHE_DIR"' EXIT
uv venv --clear --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e "../..[ray]"
export HF_HOME="${HF_HOME:-/mmfs1/gscratch/amath/$USER/.cache/huggingface}" HF_HUB_DISABLE_TELEMETRY=1
.venv/bin/python - <<'PY'
import torch, timesfm
from huggingface_hub import snapshot_download
print("torch", torch.__version__)
print(snapshot_download("google/timesfm-2.5-200m-pytorch", revision="1d952420fba87f3c6dee4f240de0f1a0fbc790e3"))
PY
