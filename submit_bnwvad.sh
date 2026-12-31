#!/bin/bash
# Usage:  ./submit_bnwvad.sh <config_name>
#   e.g.  ./submit_bnwvad.sh headline
#
# Creates runs/bnwvad_<config_name>/ -- kept separate from runs/ucf_<config>/
# (the UR-DMU runs) so nothing collides. Same pattern as submit.sh.
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: $0 <config_name>"
  exit 1
fi

CONFIG_NAME="$1"
PROJECT="$HOME/BNWVAD"   # <-- adjust if your BN-WVAD repo lives elsewhere
RUNDIR="$PROJECT/runs/bnwvad_${CONFIG_NAME}"
mkdir -p "$RUNDIR"/{models,outputs,eval_results}

echo "Submitting config '$CONFIG_NAME' -> $RUNDIR/"
JOBID=$(sbatch --parsable \
  --job-name="bnwvad_${CONFIG_NAME}" \
  --export=ALL,CONFIG_NAME="${CONFIG_NAME}",RUNDIR="${RUNDIR}" \
  --output="${RUNDIR}/bnwvad_%A_%a.out" \
  --error="${RUNDIR}/bnwvad_%A_%a.err" \
  run_bnwvad.sh)

echo "Submitted array job $JOBID (15 tasks: train + eval per seed)"
echo "Check with: squeue -j $JOBID"
echo "Once finished, aggregate with the SAME aggregate.sh/submit_aggregate.sh"
echo "from the UR-DMU pipeline -- just point it at this config:"
echo "  ./submit_aggregate.sh bnwvad_${CONFIG_NAME} \"<gpu_name>\" --after $JOBID"
echo "(edit submit_aggregate.sh's RUNDIR/PROJECT if it's hardcoded to \$HOME/URDMU)"