#!/bin/bash
# Section 2, step 2: near-axis -> DESC -> free boundary at basis 12, then flatten the coils (EXPERIMENTS.md 2.1 step 2).
#
#   bash paper/experiments/s2_designs/2_fb12.sh B|F        (GPU; poster: tens of minutes)
#
# near_axis/score_fb.py STATE --LMN 12 --a 0.12 --shells 2,4,6,8 --maxiter 60 --repair:
#   pyQSC surface at r = 0.12 m -> fixed-boundary vacuum solve at basis 12 -> free-boundary shells |m|,|n| <= k for
#   k = 2, 4, 6, 8 (VacuumBoundaryError, proximal-lsq-exact, coils fixed, GL 64 per arc), boundary repair before every
#   shell after the first (logged in score.json). Coils: near-axis coils -> PiecewisePlanarArcCoil B = 2, M 5,
#   written as a MixedCoilSet.
# Then lib/flatten_coils.py: the MixedCoilSet -> one CoilSet(NFP, sym) (CoilSetDistanceRows needs it), checked to
#   round-off against the input (positions and field on the boundary).
# Input:  runs/<D>/1_near_axis/state (first order), or with NA_STEP=1_near_axis_o2 the second-order fallback
#         (output then in runs/<D>/2_fb12_o2/, so the two paths sit side by side)
# Output: runs/<D>/2_fb12/{coils.h5, eq_nae_fixed.h5, eq_fb_k*.h5, eq_fb.h5, score.json, *.png}
#         runs/<D>/2_fb12/coils_flat.h5   <- the single stage's start (step 3), with eq_fb.h5
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}
NAE=$RUNS/$D/${NA_STEP:-1_near_axis}/state   # NA_STEP=1_near_axis_o2: the second-order fallback
OUT=$RUNS/$D/2_fb12$([ "${NA_STEP:-1_near_axis}" = 1_near_axis_o2 ] && echo _o2)
[ -f "$NAE.json" ] || { echo "run step 1 first ($NAE.json missing)"; exit 1; }
RUN_CWD=$PAPER/near_axis run_step "$OUT" \
  $PY score_fb.py "$NAE" --LMN 12 --a 0.12 --shells 2,4,6,8 --maxiter 60 --repair --out "$OUT" || exit 1
[ -f "$OUT/coils_flat.h5" ] || \
  $PY "$PAPER/lib/flatten_coils.py" "$OUT/coils.h5" "$OUT/coils_flat.h5" --eq "$OUT/eq_fb.h5" \
    2>&1 | tee "$OUT/flatten.log"
