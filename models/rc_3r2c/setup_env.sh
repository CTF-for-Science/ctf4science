#!/bin/bash
# Build the environment for the buildings dataset in ./.venv.
# Run it inside a Slurm job, from this folder:  sbatch setup_env.sh
#SBATCH --job-name=ctfb-3r2c-env
#SBATCH --account=amath
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=setup_env.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-$$" UV_CONCURRENT_DOWNLOADS=4 UV_LINK_MODE=copy
trap 'rm -rf "$UV_CACHE_DIR"' EXIT
uv venv --clear --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import numba, ray, scipy, ctf4science; print('numba', numba.__version__, 'ray', ray.__version__)"
