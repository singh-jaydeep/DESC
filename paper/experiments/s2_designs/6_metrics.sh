#!/bin/bash
# Section 2, step 6: metrics, figures and dense trace of a finished rung (EXPERIMENTS.md 2.1 step 6, 2.3 Metrics).
#
#   bash paper/experiments/s2_designs/6_metrics.sh RUNG POLISH_START        e.g.  B jac   |   F60 ones
#
# Assembles runs/<RUNG>/6_metrics/ as metrics/make_metrics.py expects (data/eq.h5 = step 5's equilibrium,
# data/coils.h5 = step 4's chosen coils, data/bounds.json = gil_qa_a0p12.json, design.json) and runs every stage
# (eq, coils, trace, transport, figures, md). Output: metrics.json, METRICS.md, figures/; compare with the poster's
# DESC2-poster/coil_sandbox/from_axis/final/design{B,F}/METRICS.md.
source "$(dirname "$0")/../common.sh"
RUNG=${1:?rung B or F60/F45/F30}; P=${2:?polish start jac/ones/pert}
OUT=$RUNS/$RUNG/6_metrics
mkdir -p "$OUT/data"
ln -sf "$RUNS/$RUNG/5_fb14/eq_fb.h5" "$OUT/data/eq.h5"
ln -sf "$RUNS/$RUNG/4_polish/$P/result.h5" "$OUT/data/coils.h5"
cp "$IN/bounds/gil_qa_a0p12.json" "$OUT/data/bounds.json"
case $RUNG in
  B) ONE="QA, NFP 2, 4 two-face hinged coils per half period, every hinge on z = 0, no fold cap; vacuum. Paper rebuild." ;;
  F*) ONE="QA, NFP 2, 5 two-face hinged coils per half period, every hinge on z = 0, fold <= ${RUNG#F} deg; vacuum. Paper rebuild." ;;
esac
cat > "$OUT/design.json" <<J
{"name": "Design $RUNG (paper)", "helicity": [1, 0], "one_line": "$ONE",
 "coil_class": "PiecewisePlanarArcCoil B = 2, M 5; hinges fixed at z = 0; bounds gil_qa_a0p12.json (Gil QA set at a = 0.12 m)"}
J
run_step "$OUT" $PY paper/metrics/make_metrics.py "$OUT"
