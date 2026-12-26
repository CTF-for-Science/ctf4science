#!/bin/bash
# Job script of submit.py: sbatch [options] job.sh [--threads N] [--publish FILE TARGET] MODEL_FOLDER SCRIPT [ARGS...]
#   --threads N            threads per process (default: SLURM_CPUS_PER_TASK)
#   --data-cache           keep one copy of the source file on the node's own disk, shared by the trials of a tuning job
#   --publish FILE TARGET  copy a result to its final place, only after the Python process has succeeded
#   --tuned-config FILE KEYS RESOLVER  apply the saved best settings just before the run
# The word SHARD in an argument is replaced by the index of the array task.
set -euo pipefail

threads=${SLURM_CPUS_PER_TASK:-1}
source_file="" target="" data_cache="" tuned_config="" keep_settings="" resolver=""
while [[ $1 == --* ]]; do
    case $1 in
        --threads) threads=$2; shift 2 ;;
        --data-cache) data_cache=1; shift ;;
        --publish) source_file=$2 target=$3; shift 3 ;;
        --tuned-config) tuned_config=$2 keep_settings=$3 resolver=$4; shift 4 ;;
        *) echo "job.sh: unknown option $1" >&2; exit 2 ;;
    esac
done
folder=$1 script=$2
shift 2
args=("${@/#SHARD\//${SLURM_ARRAY_TASK_ID:-0}/}")

for name in OMP MKL OPENBLAS NUMEXPR; do export "${name}_NUM_THREADS=$threads"; done
export NUMEXPR_MAX_THREADS=$threads PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV

cache=${CTFB_CACHE:-/mmfs1/gscratch/amath/$USER/.cache}
export HF_HOME=$cache/huggingface HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export TABPFN_DISABLE_TELEMETRY=1 TABPFN_NO_BROWSER=1 TABPFN_MODEL_CACHE_DIR=$cache/tabpfn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Ray: the tuner puts its files in $TMPDIR/ray<job>. Its memory monitor looks at the whole, shared node, so switch it off
export TMPDIR=${TMPDIR:-/tmp}
export RAY_USAGE_STATS_ENABLED=0 RAY_memory_monitor_refresh_ms=0
scratch=("$TMPDIR/ray${SLURM_JOB_ID:?}" "$TMPDIR/ctf_cache_$SLURM_JOB_ID")
if [[ -n $data_cache ]]; then export CTF4SCIENCE_CACHE_DIR=${scratch[1]}; fi
trap 'rm -rf "${scratch[@]}"' EXIT
# Ray's processes talk to each other over the node's own address; without this some of it goes to the cluster's web proxy
export no_proxy="${no_proxy:+$no_proxy,}localhost,127.0.0.1,$(hostname -i | tr ' ' ','),$(hostname -s)"
export NO_PROXY=$no_proxy grpc_proxy=""

echo "=== $(date '+%F %T') job $SLURM_JOB_ID${SLURM_ARRAY_TASK_ID:+ task $SLURM_ARRAY_TASK_ID} on $(hostname -s)," \
    "restart ${SLURM_RESTART_COUNT:-0}, ${SLURM_CPUS_PER_TASK:-1} CPUs, GPU ${CUDA_VISIBLE_DEVICES:-none}"
cd "$folder"
if [[ -n $tuned_config ]]; then
    resolved=$(mktemp "$TMPDIR/ctfb-full-$SLURM_JOB_ID.XXXXXXXX.yaml")
    scratch+=("$resolved")
    .venv/bin/python "$resolver" "${args[0]}" "$tuned_config" "$keep_settings" "$resolved"
    args[0]=$resolved
fi
echo "=== $script ${args[*]}"
status=0
# In the background, because bash handles a signal (preemption, scancel) only between foreground commands
.venv/bin/python "$script" "${args[@]}" &
pid=$!
trap 'kill -TERM $pid 2>/dev/null; wait $pid; exit 143' TERM
wait $pid || status=$?
if [[ $status == 0 && -n $target ]]; then
    mkdir -p "$(dirname "$target")"
    cp "$source_file" "$target.$SLURM_JOB_ID.tmp"
    mv "$target.$SLURM_JOB_ID.tmp" "$target"
    echo "=== wrote $target"
fi
echo "=== $(date '+%F %T') exit code $status"
exit "$status"
