#!/bin/bash
# s2, after step 3: do the single stage's coils hold nested surfaces out to the edge? (the equilibrium cannot show
# islands; only the coils' own field lines can)
#
#   bash paper/experiments/s2_designs/3b_trace.sh B|F [VARIANT]
#
# Reads     runs/<D>/3_single_stage/<VARIANT>/{coils_k6.h5, eq_k6.h5}
# Writes    runs/<D>/3b_trace/<VARIANT>/   score.json (per line: iota, surface-fit residual, nested?), lines.png
# Runs on   GPU, ~10 min on the laptop
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}; VARIANT=${2:-base}

# ---- settings ----
SS=$RESULTS/$D/3_single_stage/$VARIANT
OUT=$RUNS/$D/3b_trace/$VARIANT
# start offsets from the coils' axis on the outboard midplane (phi = 0), past the edge (~0.075 m there)
OFFSETS=0.01,0.02,0.03,0.04,0.05,0.06,0.065,0.07,0.075,0.08,0.085,0.09,0.10

ARGS=(
  "$SS/coils_k6.h5" "$SS/eq_k6.h5" "$OUT"
  --offsets $OFFSETS
  --ntransit 150               # toroidal turns per line; a line is nested if its surface-fit residual < 5e-3
)
run_step "$OUT" $PY "$CODE/trace_lines.py" "${ARGS[@]}"
