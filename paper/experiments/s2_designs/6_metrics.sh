#!/bin/bash
# s2 step 6: metrics, figures and the dense trace of a finished rung (EXPERIMENTS.md 2.1 step 6, 2.3 Metrics).
#
#   bash paper/experiments/s2_designs/6_metrics.sh RUNG POLISH_START        e.g.  B jac   |   F60 ones
#
# Reads     runs/<RUNG>/5_fb14/eq_fb.h5, runs/<RUNG>/4_polish/<POLISH_START>/result.h5
# Writes    runs/<RUNG>/6_metrics/   metrics.json, METRICS.md, figures/ (compare: the poster's final/design{B,F})
source "$(dirname "$0")/../common.sh"
RUNG=${1:?rung B or F60/F45/F30}; POLISH_START=${2:?polish start jac/ones/pert}
OUT=$RUNS/$RUNG/6_metrics

# the folder layout code/make_metrics.py expects
mkdir -p "$OUT/data"
ln -sf "$RESULTS/$RUNG/5_fb14/eq_fb.h5" "$OUT/data/eq.h5"
ln -sf "$RESULTS/$RUNG/4_polish/$POLISH_START/result.h5" "$OUT/data/coils.h5"
cp "$INPUTS/bounds/gil_qa_a0p12.json" "$OUT/data/bounds.json"
case $RUNG in
  B) ONE="QA, NFP 2, 4 two-face hinged coils per half period, every hinge on z = 0, no fold cap; vacuum. Paper rebuild." ;;
  F*) ONE="QA, NFP 2, 5 two-face hinged coils per half period, every hinge on z = 0, fold <= ${RUNG#F} deg; vacuum. Paper rebuild." ;;
esac
cat > "$OUT/design.json" <<J
{"name": "Design $RUNG (paper)", "helicity": [1, 0], "one_line": "$ONE",
 "coil_class": "PiecewisePlanarArcCoil B = 2, M 5; hinges fixed at z = 0; bounds gil_qa_a0p12.json (Gil QA set at a = 0.12 m)"}
J

# every stage: eq, coils, trace, transport, figures, md
run_step "$OUT" $PY "$CODE/make_metrics.py" "$OUT"
