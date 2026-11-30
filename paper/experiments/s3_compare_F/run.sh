#!/bin/bash
# s3: planar vs hinged vs free coils at equal bounds on the rebuilt design F, fold-60 rung (EXPERIMENTS.md 3).
#
#   bash paper/experiments/s3_compare_F/run.sh [planar] [hinged] [free]        default all; SEEDS="1 2" a subset
#   EQ=<eq.h5> STARTS=<dir> bash ...                                            VARIANT: a prototype
#
# Reads     s2_designs/runs/F60/5_fb14/eq_fb.h5; inputs/starts/compare_F_rebuilt/s<k>/<arm>.h5 (build_starts.sh)
# Writes    runs/<arm>/s<k>/ (stage2 records); runs/summary.json: best of 4 per arm, the spread, the recovery
#           R = log(planar/hinged) / log(planar/free). Then trace.sh.
source "$(dirname "$0")/../common.sh"

# ---- settings ----
EQ=${EQ:-$HERE/../s2_designs/runs/F60/5_fb14/eq_fb.h5}
[ -f "$EQ" ] || { echo "F60's final equilibrium is missing ($EQ): run s2 first"; exit 1; }
STARTS=${STARTS:-$INPUTS/starts/compare_F_rebuilt}
COMMON=(
  --eq "$EQ" --vacuum
  # objective: QuadraticFlux on LinearGrid(25,25)
  # hard constraints, identical for every arm: Gil's QA set at a = 0.12 m; |kappa| on LinearGrid(N=300); coil-coil
  # rows (gap from the coils, select 2.5 x bound, 80000 rows); plasma-coil hard minimum (32 x 32, the default);
  # currents within 1 -+ 0.5 of the mean
  --bounds "$INPUTS/bounds/gil_qa_a0p12.json"
  --curv-grid linear --curv-n 300 --cc-gap coils --cc-sel 2.5 --cc-k 80000 --current-band 0.5
  --maxiter 800
)
# the arms differ only in the coil class (set by the start) and its own terms:
#   planar  FourierPlanarCoil N 8 (normal pin)
#   hinged  PiecewisePlanarArcCoil B = 2, M 5, every hinge on z = 0, fold <= 60 deg (sides from the start)
#   free    FourierXYZCoil N 8 (phase pin, relative speed within +-0.5)
declare -A ARM_TERMS=([planar]="" [hinged]="--fix-hinge-z 0 --fold-max 60" [free]="")

for ARM in ${*:-planar hinged free}; do
  [ -n "${ARM_TERMS[$ARM]+x}" ] || { echo "unknown arm $ARM"; exit 1; }
  for k in ${SEEDS:-1 2 3 4}; do
    OUT=$RUNS/$ARM/s$k
    run_step "$OUT" $PY "$CODE/stage2.py" "${COMMON[@]}" --start "$STARTS/s$k/$ARM.h5" ${ARM_TERMS[$ARM]} \
      --out "$OUT" $DRYX
    [ "${DRY:-0}" = 1 ] || check_result "$OUT"
    grep -E "^SOLVER|^RESULT" "$OUT/run.log" 2>/dev/null | cut -c1-250
  done
done
[ "${DRY:-0}" = 1 ] || $PY "$CODE/arm_summary.py" "$RUNS/summary.json" \
  planar="$RUNS/planar/s*" hinged="$RUNS/hinged/s*" free="$RUNS/free/s*"
