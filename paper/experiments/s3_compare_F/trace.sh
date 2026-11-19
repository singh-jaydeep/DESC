#!/bin/bash
# Section 3: field-line trace of the best run of each arm (EXPERIMENTS.md 3.3): do the planar coils hold nested
# surfaces? Run after run.sh (runs/summary.json names the best run per arm).
#
#   bash paper/experiments/s3_compare_F/trace.sh
#
# trace_lines.py COILS EQ OUT --ntransit 150 --offsets 0.01..0.15 m (axis from the coils; surface fits; traced
#   surfaces vs the equilibrium's). Output: runs/<arm>/trace_s<k>/.
# OPEN: the offsets are not in the spec; proposal: 0.01-0.15 m from the axis on the outboard midplane, past the
# boundary of F (a = 0.12 m), so the last nested line is found (to confirm).
source "$(dirname "$0")/../common.sh"
EQ=$EXP/../s2_designs/runs/F60/5_fb14/eq_fb.h5
for arm in planar hinged free; do
  d=$($PY -c "import json; print(json.load(open('$RUNS/summary.json'))['$arm']['best'])") || continue; k=$(basename "$d")
  run_step "$RUNS/$arm/trace_$k" $PY paper/trace_lines.py "$d/result.h5" "$EQ" "$RUNS/$arm/trace_$k" \
    --ntransit 150 --offsets 0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15
done
