#!/bin/bash
# Section 4, step 2: hinged C, per seed: tilt <= 20 deg + pointwise |B.n|/|B| <= 2%, in ONE step from R0 (EXPERIMENTS.md
# 4.1; replaces the poster's A3 -> 4% -> 2% sequence; poster C_bn002 5.30e-3 mean / 2.3% max).
#
#   [SEEDS="1 2"] bash paper/experiments/s4_jorge/2_C.sh
#
# stage2.py (common_jorge.sh BASE) --hinge-tilt-max 20 --hinge-zmax-rel 0.025 --fold-max 60 --fold-sides-from F10
#   --bn-max 0.02 --bn-max-grid 48,96 --jac-chunk 16 (XLA_PYTHON_CLIENT_MEM_FRACTION 0.92 on the 8 GB GPU).
# Start: runs/hinged/s<k>/F60/result.h5 (R0). Output: runs/hinged/s<k>/C/.
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
for k in $SEEDLIST; do
  R0=$RUNS/hinged/s$k/F60/result.h5
  SIDES="--fold-sides-from $RUNS/hinged/s$k/F10/result.json"
  if [ "${DRY:-0}" = 1 ]; then R0=$ST/s$k/hinged.h5; SIDES=""; fi   # dry: built on the seed start
  [ -f "$R0" ] || { echo "=== seed $k: no R0 (run 1_ladder.sh)"; continue; }
  d=$RUNS/hinged/s$k/C
  run_step "$d" $PY paper/stage2.py $BASE --start "$R0" --hinge-tilt-max 20 --hinge-zmax-rel 0.025 --fold-max 60 \
    $SIDES --bn-max 0.02 --bn-max-grid 48,96 --jac-chunk 16 --out "$d" $DRYX
  [ "${DRY:-0}" = 1 ] || check_result "$d"
done
