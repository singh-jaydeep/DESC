#!/bin/bash
# s2 step 2: near-axis state -> DESC coils and equilibrium -> the coils' free boundary at basis 12
# (EXPERIMENTS.md 2.1 step 2).
#
#   bash paper/experiments/s2_designs/2_fb12.sh B|F
#   NA_STEP=1_near_axis_o2 bash ... B|F       VARIANT: from the second-order fallback (writes 2_fb12_o2/)
#
# Reads     runs/<D>/1_near_axis/state
# Writes    runs/<D>/2_fb12/   coils.h5 (MixedCoilSet), coils_flat.h5 (one CoilSet: step 3's start), eq_nae_fixed.h5,
#                              eq_fb_k2..k8.h5 (after each shell), eq_fb.h5 (the last), score.json, poincare.png
# Runs on   GPU, ~2 h on the laptop
#
# code/near_axis/score_fb.py: the near-axis coils -> PiecewisePlanarArcCoil (B = 2, M 5; exact); the near-axis surface at
#   r = 0.12 m -> a fixed-boundary vacuum equilibrium at basis 12; then free-boundary shells k = 2, 4, 6, 8 (boundary
#   modes |m|,|n| <= k free; VacuumBoundaryError, coils fixed, GL 64 nodes per arc; proximal-lsq-exact, maxiter 60);
#   the boundary angle repaired before every shell after the first. NOTE (gate 2026-11-30): nothing repairs after
#   the last shell; 2b/2c check the result.
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}

# ---- settings ----
NA_STEP=${NA_STEP:-1_near_axis}
STATE=$RESULTS/$D/$NA_STEP/state
OUT=$RUNS/$D/2_fb12$([ "$NA_STEP" = 1_near_axis_o2 ] && echo _o2)
[ -f "$STATE.json" ] || { echo "run step 1 first ($STATE.json missing)"; exit 1; }

ARGS=(
  "$STATE" --out "$OUT"
  --a 0.12                     # minor radius of the near-axis surface that seeds the equilibrium
  --LMN 12                     # equilibrium basis L = M = N = 12
  --shells 2,4,6,8 --maxiter 60
  --repair                     # boundary-angle repair before every shell after the first
)
RUN_CWD=$TOOLS/near_axis run_step "$OUT" $PY "$CODE/near_axis/score_fb.py" "${ARGS[@]}" || exit 1

# the MixedCoilSet -> one CoilSet(NFP, sym), checked to round-off (positions and field on the boundary)
[ -f "$OUT/coils_flat.h5" ] ||
  $PY "$CODE/flatten_coils.py" "$OUT/coils.h5" "$OUT/coils_flat.h5" --eq "$OUT/eq_fb.h5" 2>&1 | tee "$OUT/flatten.log"
