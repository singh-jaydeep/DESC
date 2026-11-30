#!/bin/bash
# s4 step 1: the hinged arm's fold ladder, per seed (EXPERIMENTS.md 4.1, 4.3).
#
#   [SEEDS="1 2"] bash paper/experiments/s4_jorge/1_ladder.sh
#
# Reads     inputs/starts/jorge/s<k>/hinged.h5
# Writes    runs/hinged/s<k>/F10 .. F60/   (F60 = R0; poster seed 3: mean B.n 1.41e-2, max 17.5%)
# A seed stops at a rung that crashes or ends linked; a rung that does not converge is flagged and the ladder goes on.
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"

for k in $SEEDLIST; do
  START=$STARTS/s$k/hinged.h5; SIDES=()
  # fold cap 10 -> 20 -> 30 -> 45 -> 60 deg, each rung from the previous one's coils; the fold sides fixed from
  # F10's result from F20 on; level hinges throughout
  for F in 10 20 30 45 60; do
    OUT=$RUNS/hinged/s$k/F$F
    run_step "$OUT" $PY "$CODE/stage2.py" "${COMMON[@]}" "${LEVEL[@]}" --start "$START" --fold-max $F "${SIDES[@]}" \
      --out "$OUT" $DRYX
    [ "${DRY:-0}" = 1 ] && continue          # dry: every rung built from the seed start
    check_result "$OUT"; [ $? -ge 2 ] && { echo "=== seed $k stopped at F$F"; continue 2; }
    START=$OUT/result.h5
    SIDES=(--fold-sides-from "$RUNS/hinged/s$k/F10/result.json")
  done
done
