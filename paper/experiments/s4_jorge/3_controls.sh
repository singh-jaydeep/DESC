#!/bin/bash
# Section 4, step 3: the planar and free controls, per seed, uncapped (EXPERIMENTS.md 4.1, 4.2), then the summary.
#
#   [SEEDS="1 2"] bash paper/experiments/s4_jorge/3_controls.sh [planar] [free]
#
# planar  FourierPlanarCoil N 8. Plasma-coil ROWS, pre-approved on the poster evidence (the hard minimum stalled every
#         subproblem while d_pc was active): --pc-mode rows --pc-plasma-mn 128,512 --pc-k 40000 --row-n 384 (row gap
#         5.8 mm on Jorge's boundary).
# free    FourierXYZCoil N 8, phase pin + speed within +-0.5; plasma-coil hard minimum (BASE).
# No pointwise cap on either: compared on mean B.n; the hinged 2% max is a property of the hinged result.
# Start: inputs/starts/jorge/s<k>/{planar,free}.h5. Output: runs/{planar,free}/s<k>/, then runs/summary.json
# (../arm_summary.py: hinged = runs/hinged/s*/C; recovery R = log(planar/hinged) / log(planar/free)).
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
for arm in ${*:-planar free}; do
  X=$([ "$arm" = planar ] && echo "--pc-mode rows --pc-plasma-mn 128,512 --pc-k 40000" || echo "")
  for k in $SEEDLIST; do
    d=$RUNS/$arm/s$k
    # the planar --pc-plasma-mn and --row-n come after BASE, so they override it
    run_step "$d" $PY paper/stage2.py $BASE --start "$ST/s$k/$arm.h5" $X \
      $([ "$arm" = planar ] && echo "--row-n 384") --out "$d" $DRYX
    [ "${DRY:-0}" = 1 ] || check_result "$d"
  done
done
[ "${DRY:-0}" = 1 ] || $PY "$EXP/../arm_summary.py" "$RUNS/summary.json" planar="$RUNS/planar/s*" hinged="$RUNS/hinged/s*/C" \
  free="$RUNS/free/s*"
