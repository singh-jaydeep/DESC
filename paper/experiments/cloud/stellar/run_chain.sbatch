#!/bin/bash
# stellar-AI: chains of one-run jobs. Each job runs one line of a job list, then the next job of its chain
# (line + N) runs, so N chains keep at most N GPUs busy.
#
#   bash paper/experiments/cloud/stellar/start_chains.sh <list> <N>        (from the checkout)
#
# Why (decided 2026-11-30, user): an 8 h gpu-medium lane waited behind 8-GPU jobs on a full partition; short
# gpu-short jobs (45 min) get the higher QOS priority and fit backfill gaps. Each job submits its successor at
# its start with --dependency=afterany on itself (so it queues while this one runs, but cannot run beside it); if
# that submit fails (the QOS allows 10 submitted jobs per user), it retries at the end. Runs already DONE are
# skipped when choosing the successor. Launch rows go to cluster_logs/LOG_rows.md (merged on the laptop).
#SBATCH -p gpu
#SBATCH -q gpu-short
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o cluster_logs/%x_%j.out
set -uo pipefail
LIST=$1; N=$2; I=$3
cd "$SLURM_SUBMIT_DIR"
ENV=${ENV:-/scratch/gpfs/EKOLEMEN/jaydeeps/envs/desc-paper-cu13}
export PATH=$ENV/bin:$PATH NO_CAP=1
export LOGFILE=${LOGFILE:-$SLURM_SUBMIT_DIR/cluster_logs/LOG_rows.md}
ME=paper/experiments/cloud/stellar/run_chain.sbatch

done_run() {  # 0 if the run of job name $1 is finished (s1 names; other sections never skipped)
  local IFS=_; read -r s cfg cls cap seed <<< "$1"
  [ "$s" = s1 ] || return 1
  [ "$cap" = nocap ] || cap=turn$cap
  [ -f "paper/experiments/s1_faces/runs/$cfg/$cls/$cap/$seed/DONE" ]
}
next_index() {  # the next line of this chain whose run is not finished, or empty
  local j=$((I + N)) total name
  total=$(grep -c . "$LIST")
  while [ "$j" -lt "$total" ]; do
    name=$(sed -n "$((j + 1))p" "$LIST")
    done_run "$name" || { echo "$j"; return; }
    j=$((j + N))
  done
}
submit_next() {  # $1 = extra sbatch flags
  local j; j=$(next_index)
  [ -z "$j" ] && { echo "chain ends after line $I"; return 0; }
  sbatch $1 ${TLIM:+-t $TLIM} -J "$SLURM_JOB_NAME" "$ME" "$LIST" "$N" "$j"
}

NAME=$(sed -n "$((I + 1))p" "$LIST")
echo "[$(date +%T)] line $I: $NAME on $(hostname) gpu $CUDA_VISIBLE_DEVICES, commit $(git rev-parse --short HEAD)"
NEXT_OK=0
submit_next "--dependency=afterany:$SLURM_JOB_ID" && NEXT_OK=1
if ! done_run "$NAME"; then
  CMD=$(python -c "import sys; sys.path.insert(0, 'paper/experiments/cloud'); import jobs; print(jobs.JOBS['$NAME']['cmd'])")
  echo "[$(date +%T)] $CMD"
  bash -c "$CMD" || echo "[$(date +%T)] $NAME exited $?"
else
  echo "already DONE"
fi
echo "[$(date +%T)] finished $NAME"
if [ "$NEXT_OK" = 0 ]; then  # the early submit failed: retry for up to 10 min
  for k in $(seq 10); do submit_next "" && break; echo "submit failed, retry $k"; sleep 60; done
fi
