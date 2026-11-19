#!/bin/bash
# Section 2, step 5: free boundary at basis 14 with the polished coils: the final equilibrium (EXPERIMENTS.md 2.1
# step 5, settings 2.3).
#
#   bash paper/experiments/s2_designs/5_fb14.sh RUNG POLISH_START [SS_VARIANT]     e.g.  B jac   |   F60 ones
#
# free_boundary.py EQ_k6 COILS OUT --LMN 14 --shells 14 --maxiter 60 --solve-tol 1e-8 --chunk 400 --bounds ...:
#   re-solve at basis 14, then one shell k = 14: VacuumBoundaryError (coils fixed, GL 64 per arc) with
#   ForceBalance, FixCurrent, FixPressure, FixPsi as proximal constraints, proximal-lsq-exact, ftol 1e-8,
#   xtol 1e-10, gtol 1e-8, inner solve tol 1e-8. POLISH_START = the best of step 4 (chosen by hand, see LOG.md).
# Input:  runs/<D>/3_single_stage/<SS_VARIANT>/eq_k6.h5, runs/<RUNG>/4_polish/<POLISH_START>/result.h5
# Output: runs/<RUNG>/5_fb14/{eq_fb.h5, score.json, poincare.png}
# Compute: basis-14 shells took 1.4-2.4 h on the laptop (poster).
source "$(dirname "$0")/../common.sh"
RUNG=${1:?rung B or F60/F45/F30}; P=${2:?polish start jac/ones/pert}; V=${3:-base}
D=${RUNG:0:1}
OUT=$RUNS/$RUNG/5_fb14
run_step "$OUT" $PY paper/free_boundary.py "$RUNS/$D/3_single_stage/$V/eq_k6.h5" \
  "$RUNS/$RUNG/4_polish/$P/result.h5" "$OUT" --LMN 14 --shells 14 --maxiter 60 --solve-tol 1e-8 --chunk 400 \
  --bounds "$IN/bounds/gil_qa_a0p12.json"
