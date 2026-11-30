#!/bin/bash
# Section 2, gate after step 2 (EXPERIMENTS.md 2.1): do the step-2 coils hold nested surfaces out to the free-boundary
# edge? The Poincare plot of score_fb.py starts lines out to rho 1.1 and autoscales, so it cannot answer this.
#
#   bash paper/experiments/s2_designs/2b_gate_trace.sh B|F         trace + zoom
#   ZOOM=0 bash paper/experiments/s2_designs/2b_gate_trace.sh B|F  trace only (the surface-fit residuals answer the gate)
#
# trace_lines.py runs/<D>/2_fb12/coils_flat.h5 eq_fb.h5 -> runs/<D>/2b_gate_trace/: axis from the coils, lines from
#   the outboard midplane (phi = 0) at the offsets below, 150 toroidal turns, surface fit per line (nested if the
#   relative residual < 5e-3). The free-boundary edge is ~0.074 m from the axis at phi = 0 (B 0.0750, F 0.0731),
#   so the offsets run past it.
# Unless ZOOM=0: zoom_poincare.py --band 0.05:0.09:0.005 (600 turns) around the edge: island chains show as rows of O's.
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}
FB=$RUNS/$D/2_fb12
OUT=$RUNS/$D/2b_gate_trace
mkdir -p "$OUT"
run_step "$OUT" $PY paper/trace_lines.py "$FB/coils_flat.h5" "$FB/eq_fb.h5" "$OUT" --ntransit 150 \
  --offsets 0.01,0.02,0.03,0.04,0.05,0.06,0.065,0.07,0.075,0.08,0.085,0.09,0.10 || exit 1
[ "${ZOOM:-1}" = 0 ] && exit 0
(cd "$REPO" && $PY "$EXP/s4_jorge/zoom_poincare.py" "$OUT" --band 0.05:0.09:0.005) 2>&1 | tee "$OUT/zoom.log"
