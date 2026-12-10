#!/bin/bash
# Start N chains of run_chain.sbatch over a job list (from the checkout): bash start_chains.sh <list> <N>
# Chain c starts at line c; each job submits its successor (line + N). Name: <list basename>-c<c>.
set -euo pipefail
LIST=$(readlink -f "$1"); N=$2
mkdir -p cluster_logs
for c in $(seq 0 $((N - 1))); do
  sbatch ${TLIM:+-t $TLIM} -J "$(basename "$LIST" .txt)-c$c" paper/experiments/cloud/stellar/run_chain.sbatch "$LIST" "$N" "$c"
done
