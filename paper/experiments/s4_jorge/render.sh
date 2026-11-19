#!/bin/bash
# Section 4: renders for the bounds-by-eye check (EXPERIMENTS.md 4.2) and for judging results.
#
#   bash paper/experiments/s4_jorge/render.sh starts      every seed's planar / hinged / free start
#   bash paper/experiments/s4_jorge/render.sh R0          every seed's ladder end (hinged/s<k>/F60, = R0)
#   bash paper/experiments/s4_jorge/render.sh final       every seed's C, planar and free results
#
# Before the first production run: show `starts` and `R0` to the user against gil_jorge_L40.json (coils of 2.94 m
# should wrap the plasma without slack loops; the 0.0588 m clearance should look like a real gap between neighbours
# at 12 coils per half period) and get the bounds confirmed. Output: runs/renders/<what>.html (open in a browser).
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
what=${1:?starts, R0 or final}
H=()
for k in $SEEDLIST; do
  case $what in
    starts) for a in planar hinged free; do H+=(--h5 "s${k}_$a=$ST/s$k/$a.h5"); done ;;
    R0) H+=(--h5 "s${k}_R0=$RUNS/hinged/s$k/F60/result.h5") ;;
    final) H+=(--h5 "s${k}_C=$RUNS/hinged/s$k/C/result.h5" --h5 "s${k}_planar=$RUNS/planar/s$k/result.h5"
               --h5 "s${k}_free=$RUNS/free/s$k/result.h5") ;;
  esac
done
mkdir -p "$RUNS/renders"
render "$RUNS/renders/$what.html" --eq "$EQ" --bounds "$BND" --vacuum --title "Jorge 2022 QI: $what" "${H[@]}"
