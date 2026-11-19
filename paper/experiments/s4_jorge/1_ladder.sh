#!/bin/bash
# Section 4, step 1: the hinged arm's fold ladder, per seed (EXPERIMENTS.md 4.1, 4.3).
#
#   [SEEDS="1 2"] bash paper/experiments/s4_jorge/1_ladder.sh
#
# stage2.py (common_jorge.sh BASE) with level hinges (each coil's hinges at one height, mid-height within 0.025 m of
# the axis) and a fold cap F = 10 -> 20 -> 30 -> 45 -> 60 deg, each rung from the previous one's coils; fold sides
# fixed from F10's result from F20 on. F60 is R0 (poster, seed 3: mean B.n 1.41e-2, max 17.5%).
# Start: inputs/starts/jorge/s<k>/hinged.h5. Output: runs/hinged/s<k>/F10 .. F60/. A seed stops at a rung that
# crashes or ends linked; a rung that does not converge is flagged and the ladder goes on.
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
for k in $SEEDLIST; do
  start=$ST/s$k/hinged.h5; sides=""
  for f in 10 20 30 45 60; do
    d=$RUNS/hinged/s$k/F$f
    run_step "$d" $PY paper/stage2.py $BASE --start "$start" $LEVEL --fold-max $f $sides --out "$d" $DRYX
    [ "${DRY:-0}" = 1 ] && continue   # dry: every rung is built from the seed start, sides from the start
    check_result "$d"; [ $? -ge 2 ] && { echo "=== seed $k stopped at F$f"; continue 2; }
    start=$d/result.h5
    sides="--fold-sides-from $RUNS/hinged/s$k/F10/result.json"
  done
done
