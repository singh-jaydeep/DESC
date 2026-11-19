#!/bin/bash
# Section 4, step 4: field-line trace of the best hinged C run (EXPERIMENTS.md 4.1, 4.3); poster C_bn002 nested out
# to offset ~0.18 m.
#
#   bash paper/experiments/s4_jorge/4_trace.sh            (after 3_controls.sh wrote runs/summary.json)
#
# trace_lines.py COILS EQ OUT --ntransit 150 --offsets 0.02,0.04,...,0.20 (axis from the coils, surface fits M 16
# N 16, residual tolerance 5e-3), then zoom_poincare.py --band 0.15:0.20:0.005 (600 transits) at the edge.
# Output: runs/hinged/trace_<seed>/.
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
best=$($PY -c "import json; print(json.load(open('$RUNS/summary.json'))['hinged']['best'])") || exit 1
seed=$(basename "$(dirname "$best")")
out=$RUNS/hinged/trace_$seed
run_step "$out" $PY paper/trace_lines.py "$best/result.h5" "$EQ" "$out" --ntransit 150 \
  --offsets 0.02,0.04,0.06,0.08,0.10,0.12,0.14,0.16,0.18,0.20 || exit 1
(cd "$REPO" && $PY "$EXP/zoom_poincare.py" "$out" --band 0.15:0.20:0.005) 2>&1 | tee "$out/zoom.log"
