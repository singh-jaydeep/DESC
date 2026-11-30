#!/bin/bash
# s2 step 5: the final equilibrium, the polished coils' free boundary at basis 14 (EXPERIMENTS.md 2.1 step 5, 2.3).
#
#   bash paper/experiments/s2_designs/5_fb14.sh RUNG POLISH_START [SS_VARIANT]     e.g.  B jac   |   F60 ones
#
# POLISH_START: the best of step 4 (chosen by hand, see LOG.md).
# Reads     runs/<D>/3_single_stage/<SS_VARIANT>/eq_k6.h5, runs/<RUNG>/4_polish/<POLISH_START>/result.h5
# Writes    runs/<RUNG>/5_fb14/   eq_fb.h5, score.json, poincare.png
# Runs on   GPU, 1.4-2.4 h on the laptop (poster)
source "$(dirname "$0")/../common.sh"
RUNG=${1:?rung B or F60/F45/F30}; POLISH_START=${2:?polish start jac/ones/pert}; SS_VARIANT=${3:-base}
D=${RUNG:0:1}
OUT=$RUNS/$RUNG/5_fb14

ARGS=(
  "$RESULTS/$D/3_single_stage/$SS_VARIANT/eq_k6.h5" "$RESULTS/$RUNG/4_polish/$POLISH_START/result.h5" "$OUT"
  # re-solve at basis 14, then one free-boundary shell with every mode free: VacuumBoundaryError (coils fixed,
  # GL 64 per arc), ForceBalance/FixCurrent/FixPressure/FixPsi as proximal constraints, proximal-lsq-exact
  --LMN 14 --shells 14 --maxiter 60 --solve-tol 1e-8 --chunk 400
  --bounds "$INPUTS/bounds/gil_qa_a0p12.json"     # for the dense coil check in score.json
)
run_step "$OUT" $PY "$CODE/free_boundary.py" "${ARGS[@]}"
