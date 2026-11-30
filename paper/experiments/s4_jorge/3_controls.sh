#!/bin/bash
# s4 step 3: the planar and free controls, per seed, no pointwise cap (EXPERIMENTS.md 4.1, 4.2), then the summary.
#
#   [SEEDS="1 2"] bash paper/experiments/s4_jorge/3_controls.sh [planar] [free]
#
# Reads     inputs/starts/jorge/s<k>/{planar,free}.h5; runs/hinged/s*/C (for the summary)
# Writes    runs/{planar,free}/s<k>/; runs/summary.json (recovery R = log(planar/hinged) / log(planar/free))
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"

# planar: plasma-coil ROWS instead of the hard minimum (pre-approved on the poster evidence: the hard minimum stalled
# every subproblem while d_pc was active); rows on 128 x 512 plasma points, 40000 rows, 769 nodes per coil (row gap
# 5.8 mm on Jorge's boundary). These come after COMMON, so they override it.
declare -A ARM_TERMS=([planar]="--pc-mode rows --pc-plasma-mn 128,512 --pc-k 40000 --row-n 384" [free]="")

for ARM in ${*:-planar free}; do
  for k in $SEEDLIST; do
    OUT=$RUNS/$ARM/s$k
    run_step "$OUT" $PY "$CODE/stage2.py" "${COMMON[@]}" --start "$STARTS/s$k/$ARM.h5" ${ARM_TERMS[$ARM]} \
      --out "$OUT" $DRYX
    [ "${DRY:-0}" = 1 ] || check_result "$OUT"
  done
done
[ "${DRY:-0}" = 1 ] || $PY "$CODE/arm_summary.py" "$RUNS/summary.json" \
  planar="$RUNS/planar/s*" hinged="$RUNS/hinged/s*/C" free="$RUNS/free/s*"
