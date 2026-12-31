#!/bin/bash
# Usage:  ./submit_aggregate_bnwvad.sh <config_name> [gpu_name] [--after <jobid>]
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: $0 <config_name> [gpu_name] [--after <jobid>]"
  exit 1
fi

CONFIG_NAME="$1"
GPU_NAME="${2:-h100}"
PROJECT="$HOME/BNWVAD"   # <-- adjust if your BN-WVAD repo lives elsewhere
RUNDIR="$PROJECT/runs/bnwvad_${CONFIG_NAME}"

DEPENDENCY_ARGS=()
if [ "${3:-}" == "--after" ] && [ -n "${4:-}" ]; then
  DEPENDENCY_ARGS=(--dependency="afterok:$4")
  echo "Chaining after job $4"
fi

echo "Submitting aggregate for '$CONFIG_NAME' -> $RUNDIR/eval_results/"
sbatch \
  --job-name="bnwvad_agg_${CONFIG_NAME}" \
  --export=ALL,CONFIG_NAME="${CONFIG_NAME}",RUNDIR="${RUNDIR}",GPU_NAME="${GPU_NAME}" \
  --output="${RUNDIR}/aggregate_%j.out" \
  --error="${RUNDIR}/aggregate_%j.err" \
  "${DEPENDENCY_ARGS[@]}" \
  aggregate_bnwvad.sh