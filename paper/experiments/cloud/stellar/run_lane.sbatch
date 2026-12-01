#!/bin/bash
# stellar-AI: one lane = one GPU working through its share of a job list, one run after another.
#
#   sbatch --array=0-3 paper/experiments/cloud/stellar/run_lane.sbatch <list>     4 lanes = 4 GPUs at a time
#
# <list>: one cloud/jobs.py job name per line (make_list.py). Lane L of N runs lines L, L+N, L+2N, ...
# (interleaved, so every lane gets a mix of classes). Finished runs (DONE) are skipped by the drivers, so a lane
# can be resubmitted. Why lanes: the gpu-short/gpu-medium QOS allow 10 submitted jobs per user, so a 120-task
# array is refused; lanes keep exactly N GPUs busy without a daemon on the login node.
# Environment: cloud/stellar/requirements-cu13.txt in $ENV (README.md here).
#SBATCH -J s1-lane
#SBATCH -p gpu
#SBATCH -q gpu-medium
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o cluster_logs/%x_%A_%a.out
set -uo pipefail
LIST=$(readlink -f "$1")
cd "$SLURM_SUBMIT_DIR"
ENV=${ENV:-/scratch/gpfs/EKOLEMEN/jaydeeps/envs/desc-paper-cu13}
export PATH=$ENV/bin:$PATH NO_CAP=1
# launch rows go to a side file, not the experiments' LOG.md, so the checkout stays clean for git pull;
# merge them into LOG.md on the laptop when the records come back
export LOGFILE=${LOGFILE:-$SLURM_SUBMIT_DIR/cluster_logs/LOG_rows.md}
N=${SLURM_ARRAY_TASK_COUNT:-1}
L=${SLURM_ARRAY_TASK_ID:-0}
echo "lane $L of $N on $(hostname), gpu $CUDA_VISIBLE_DEVICES, commit $(git rev-parse --short HEAD), list $LIST"
i=0
while read -r NAME; do
  [ -z "$NAME" ] && continue
  if [ $((i % N)) -eq "$L" ]; then
    CMD=$(python -c "import sys; sys.path.insert(0, 'paper/experiments/cloud'); import jobs; print(jobs.JOBS['$NAME']['cmd'])")
    echo "[$(date +%T)] $NAME: $CMD"
    bash -c "$CMD" || echo "[$(date +%T)] $NAME exited $?"
  fi
  i=$((i + 1))
done < "$LIST"
echo "[$(date +%T)] lane $L done"
