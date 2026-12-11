#!/bin/bash
# stellar-AI: one job runs several runs of a job list in sequence (decided 2026-12-10, user: fewer, longer jobs;
# chains of one-run 2 h jobs lost all four Jorge arc6 seeds to the time limit).
#
#   sbatch -J <name> paper/experiments/cloud/stellar/run_pack.sbatch <list> <first line (0-based)> <count>
#
# Runs already DONE are skipped. Time guard: a run starts only if at least GUARD_MIN minutes (default 80, a
# maxiter-800 Jorge run at the expected ~5.5 s/it on the B200) are left of the job's limit, so a run is never cut;
# the ones not started are printed (NOT STARTED) for the next job. Launch rows go to cluster_logs/LOG_rows.md.
#SBATCH -p gpu
#SBATCH -q gpu-short
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o cluster_logs/%x_%j.out
set -uo pipefail
LIST=$1; FIRST=$2; COUNT=$3
cd "$SLURM_SUBMIT_DIR"
ENV=${ENV:-/scratch/gpfs/EKOLEMEN/jaydeeps/envs/desc-paper-cu13}
export PATH=$ENV/bin:$PATH NO_CAP=1
export LOGFILE=${LOGFILE:-$SLURM_SUBMIT_DIR/cluster_logs/LOG_rows.md}
GUARD_MIN=${GUARD_MIN:-80}
T0=$(date +%s)
LIMIT_S=$(squeue -h -j "$SLURM_JOB_ID" -o %l | awk -F'[-:]' '{n=NF; s=$n+60*$(n-1); if(n>2)s+=3600*$(n-2); if(n>3)s+=86400*$(n-3); print s}')

done_run() {  # 0 if the run of job name $1 is finished (s1 names)
  local IFS=_; read -r s cfg cls cap seed <<< "$1"
  [ "$cap" = nocap ] || cap=turn$cap
  [ -f "paper/experiments/s1_faces/runs/$cfg/$cls/$cap/$seed/DONE" ]
}

echo "[$(date +%T)] lines $FIRST..$((FIRST + COUNT - 1)) of $LIST on $(hostname) gpu $CUDA_VISIBLE_DEVICES," \
  "commit $(git rev-parse --short HEAD), limit ${LIMIT_S}s, guard ${GUARD_MIN} min"
for j in $(seq "$FIRST" $((FIRST + COUNT - 1))); do
  NAME=$(sed -n "$((j + 1))p" "$LIST"); [ -z "$NAME" ] && break
  if done_run "$NAME"; then echo "[$(date +%T)] $NAME already DONE"; continue; fi
  LEFT=$((LIMIT_S - ($(date +%s) - T0)))
  if [ "$LEFT" -lt $((GUARD_MIN * 60)) ]; then
    echo "[$(date +%T)] NOT STARTED $NAME (line $j): $((LEFT / 60)) min left < guard"; continue
  fi
  CMD=$(python -c "import sys; sys.path.insert(0, 'paper/experiments/cloud'); import jobs; print(jobs.JOBS['$NAME']['cmd'])")
  t=$(date +%s); echo "[$(date +%T)] start $NAME ($((LEFT / 60)) min left): $CMD"
  bash -c "$CMD" || echo "[$(date +%T)] $NAME exited $?"
  echo "[$(date +%T)] end $NAME after $(( ($(date +%s) - t) / 60 )) min, DONE $(done_run "$NAME" && echo yes || echo no)"
done
echo "[$(date +%T)] pack finished"
