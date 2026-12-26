#!/bin/bash
# Build the TimesFM-3 environment in ./.venv and fetch the pinned weights.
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
import torch
from huggingface_hub import snapshot_download
from timesfm3_buildings import REPO, REVISION

print("torch", torch.__version__)
print(snapshot_download(REPO, revision=REVISION))
PY
