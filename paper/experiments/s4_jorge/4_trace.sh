#!/bin/bash
# s4 step 4: field lines of the best hinged C run (EXPERIMENTS.md 4.1, 4.3); poster C_bn002 nested to offset ~0.18 m.
#
#   bash paper/experiments/s4_jorge/4_trace.sh            after 3_controls.sh (runs/summary.json)
#
# Writes    runs/hinged/trace_s<k>/   score.json, lines.png, zoom_*.png
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
BEST=$($PY -c "import json; print(json.load(open('$RESULTS/summary.json'))['hinged']['best'])") || exit 1
OUT=$RUNS/hinged/trace_$(basename "$(dirname "$BEST")")

# lines from the coils' axis at these offsets (m), 150 turns, surface fits M 16 N 16, nested if residual < 5e-3
run_step "$OUT" $PY "$CODE/trace_lines.py" "$BEST/result.h5" "$EQ" "$OUT" --ntransit 150 \
  --offsets 0.02,0.04,0.06,0.08,0.10,0.12,0.14,0.16,0.18,0.20 || exit 1
# zoom at the edge: 600-turn sections, island chains show as rows of O's
(cd "$REPO" && $PY "$CODE/zoom_poincare.py" "$OUT" --band 0.15:0.20:0.005) 2>&1 | tee "$OUT/zoom.log"
