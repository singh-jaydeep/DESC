#!/bin/bash
# s2, gate after step 2 (EXPERIMENTS.md 2.1): do the step-2 coils hold nested surfaces out to the edge?
#
#   bash paper/experiments/s2_designs/2b_gate_trace.sh B|F          trace + zoom
#   ZOOM=0 bash ... B|F                                              trace only (the surface fits answer the gate)
#
# Reads     runs/<D>/2_fb12/{coils_flat.h5, eq_fb.h5}
# Writes    runs/<D>/2b_gate_trace/   score.json (per line: iota, surface-fit residual, nested?), lines.png,
#                                     crossings.npz; zoom_*.png
# Runs on   GPU, ~10 min per design on the laptop (cloud job s2_gate_<D>)
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}

# ---- settings ----
FB=$RESULTS/$D/2_fb12
OUT=$RUNS/$D/2b_gate_trace
# start offsets from the coils' axis on the outboard midplane (phi = 0), past the edge (~0.074 m there, B and F)
OFFSETS=0.01,0.02,0.03,0.04,0.05,0.06,0.065,0.07,0.075,0.08,0.085,0.09,0.10

ARGS=(
  "$FB/coils_flat.h5" "$FB/eq_fb.h5" "$OUT"
  --offsets $OFFSETS
  --ntransit 150               # toroidal turns per line; a line is nested if its surface-fit residual < 5e-3
)
run_step "$OUT" $PY "$CODE/trace_lines.py" "${ARGS[@]}" || exit 1

# zoom: 600-turn sections around the edge, where island chains show as rows of O's
[ "${ZOOM:-1}" = 0 ] && exit 0
(cd "$REPO" && $PY "$CODE/zoom_poincare.py" "$OUT" --band 0.05:0.09:0.005) 2>&1 | tee "$OUT/zoom.log"
