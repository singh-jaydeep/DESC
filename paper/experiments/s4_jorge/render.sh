#!/bin/bash
# s4: 3D renders to judge coils by eye (EXPERIMENTS.md 4.2): coils of 2.94 m should wrap the plasma without slack
# loops; the 0.0588 m clearance should look like a real gap between neighbours at 12 coils per half period.
#
#   bash paper/experiments/s4_jorge/render.sh starts      every seed's planar / hinged / free start (confirmed by the
#                                                         user 2026-11-30)
#   bash paper/experiments/s4_jorge/render.sh R0          every seed's ladder end (hinged/s<k>/F60): show the user
#   bash paper/experiments/s4_jorge/render.sh final       every seed's C, planar and free results
#
# Writes    runs/renders/<what>.html (open in a browser; local only, not in git)
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
WHAT=${1:?starts, R0 or final}
H=()
for k in $SEEDLIST; do
  case $WHAT in
    starts) for ARM in planar hinged free; do H+=(--h5 "s${k}_$ARM=$STARTS/s$k/$ARM.h5"); done ;;
    R0) H+=(--h5 "s${k}_R0=$RESULTS/hinged/s$k/F60/result.h5") ;;
    final) H+=(--h5 "s${k}_C=$RESULTS/hinged/s$k/C/result.h5" --h5 "s${k}_planar=$RESULTS/planar/s$k/result.h5"
               --h5 "s${k}_free=$RESULTS/free/s$k/result.h5") ;;
  esac
done
mkdir -p "$RUNS/renders"
render "$RUNS/renders/$WHAT.html" --eq "$EQ" --bounds "$BOUNDS" --vacuum --title "Jorge 2022 QI: $WHAT" "${H[@]}"
