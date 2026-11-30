#!/bin/bash
# s4 step 2: hinged C, per seed: tilt <= 20 deg and pointwise |B.n|/|B| <= 2%, in one step from R0 (EXPERIMENTS.md
# 4.1; replaces the poster's A3 -> 4% -> 2% sequence; poster C_bn002: 5.30e-3 mean, 2.3% max).
#
#   [SEEDS="1 2"] bash paper/experiments/s4_jorge/2_C.sh
#
# Reads     runs/hinged/s<k>/F60/result.h5 (R0), F10/result.json (fold sides)
# Writes    runs/hinged/s<k>/C/
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"

for k in $SEEDLIST; do
  R0=$RUNS/hinged/s$k/F60/result.h5
  SIDES=(--fold-sides-from "$RUNS/hinged/s$k/F10/result.json")
  if [ "${DRY:-0}" = 1 ]; then R0=$STARTS/s$k/hinged.h5; SIDES=(); fi   # dry: built on the seed start
  [ -f "$R0" ] || { echo "=== seed $k: no R0 (run 1_ladder.sh)"; continue; }
  OUT=$RUNS/hinged/s$k/C
  ARGS=(
    "${COMMON[@]}" --start "$R0" --out "$OUT"
    --hinge-tilt-max 20 --hinge-zmax-rel 0.025       # hinges tilted at most 20 deg, mid-height within 0.025 m
    --fold-max 60 "${SIDES[@]}"
    --bn-max 0.02 --bn-max-grid 48,96                # pointwise |B.n|/|B| <= 2% on 48 x 96
    --jac-chunk 16                                   # memory (8 GB GPU)
  )
  run_step "$OUT" $PY "$CODE/stage2.py" "${ARGS[@]}" $DRYX
  [ "${DRY:-0}" = 1 ] || check_result "$OUT"
done
