#!/bin/bash
# s3: field lines of the best run of each arm (EXPERIMENTS.md 3.3): do the planar coils hold nested surfaces?
#
#   bash paper/experiments/s3_compare_F/trace.sh        after run.sh (runs/summary.json names the best per arm)
#
# Writes    runs/<arm>/trace_s<k>/   score.json (per line: iota, surface-fit residual, nested?), lines.png
source "$(dirname "$0")/../common.sh"

# ---- settings ----
EQ=$HERE/../s2_designs/runs/F60/5_fb14/eq_fb.h5
OFFSETS=0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15   # m from the axis, past the
                                                                                    # edge (a = 0.12; decided 11-19)
for ARM in planar hinged free; do
  BEST=$($PY -c "import json; print(json.load(open('$RESULTS/summary.json'))['$ARM']['best'])") || continue
  OUT=$RUNS/$ARM/trace_$(basename "$BEST")
  run_step "$OUT" $PY "$CODE/trace_lines.py" "$BEST/result.h5" "$EQ" "$OUT" --ntransit 150 --offsets $OFFSETS
done
