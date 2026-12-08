#!/bin/bash
# s2 step 4: stage-2 polish on the single stage's equilibrium, every coil bound hard, best of 3 starts
# (EXPERIMENTS.md 2.1 step 4, 2.2.6, 2.3).
#
#   bash paper/experiments/s2_designs/4_polish.sh B|F [SS_VARIANT]          one rung: B, or F60
#   FOLD=45 FROM=<coils.h5> EQ=<eq.h5> bash ... F                          VARIANT: F's 45 / 30 rungs (2.2.2)
#
# Reads     runs/<D>/3_single_stage/<SS_VARIANT>/{eq_k6.h5, coils_k6.h5}
# Writes    runs/<RUNG>/4_polish/{jac,ones,pert}/   stage2 records (run.log, result.h5, result.json, ...)
# Runs on   GPU
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}; SS_VARIANT=${2:-base}

# ---- settings ----
case $D in
  B) RUNG=B; PER_DESIGN=(--cc-k 80000) ;;
  # F: 147584 coil-coil rows in band at F60's start (dry build 2026-12-08), so 200000 slots
  F) RUNG=F${FOLD:-60}; PER_DESIGN=(--fold-max "${FOLD:-60}" --cc-k 200000) ;;
  *) echo "design B or F"; exit 1 ;;
esac
SS=$RESULTS/$D/3_single_stage/$SS_VARIANT
EQ=${EQ:-$SS/eq_k6.h5}
START=${FROM:-$SS/coils_k6.h5}
OUT=$RUNS/$RUNG/4_polish

COMMON=(
  --eq "$EQ" --vacuum
  # objective: QuadraticFlux on the fixed boundary, LinearGrid(25,25)
  # hard constraints: Gil's QA set at a = 0.12 m; |kappa| on LinearGrid(N=300); coil-coil rows (gap from the coils,
  # select 2.5 x bound; k per design above: B 80000, F 200000); plasma-coil hard minimum (32 x 32, the default)
  --bounds "$INPUTS/bounds/gil_qa_a0p12.json"
  --curv-grid linear --curv-n 300 --cc-gap coils --cc-sel 2.5
  # coil class: hinges on z = 0; currents free apart from the fixed sum (no current band in the polish:
  # decided 2026-12-08, user: "the coil current constraint seems unnecessary")
  --fix-hinge-z 0 "${PER_DESIGN[@]}"
  # solver: lsq-auglag-composite (section 0 defaults)
  --maxiter 800
)

# start 1, jac: x_scale "jac" (the default)
run_step "$OUT/jac" $PY "$CODE/stage2.py" "${COMMON[@]}" --start "$START" --out "$OUT/jac" $DRYX
# start 2, ones: x_scale 1 (8a: the two basins were chosen by x_scale)
run_step "$OUT/ones" $PY "$CODE/stage2.py" "${COMMON[@]}" --start "$START" --options '{"x_scale": 1.0}' \
  --out "$OUT/ones" $DRYX
# start 3, pert: the start moved by 1 mm along one seeded random direction (hinges kept on z = 0)
mkdir -p "$OUT/pert"
[ -f "$OUT/pert/start_pert.h5" ] || (cd "$REPO" && $PY "$CODE/perturb_coils.py" "$START" "$OUT/pert/start_pert.h5" \
  --amp 1e-3 --seed 1 --keep-hinge-z | tee "$OUT/pert/perturb.log")
run_step "$OUT/pert" $PY "$CODE/stage2.py" "${COMMON[@]}" --start "$OUT/pert/start_pert.h5" --out "$OUT/pert" $DRYX

# the three side by side (choose by hand, note it in LOG.md)
[ "${DRY:-0}" = 1 ] && exit 0
$PY - "$OUT" <<'PY'
import glob, json, os, sys
print(f"{'start':6s} {'success':8s} {'bn_mean':>10s} {'bn_max':>10s} {'linked':6s} margins (value/bound)")
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*", "result.json"))):
    r = json.load(open(d)); m = r["result"]
    print(f"{os.path.basename(os.path.dirname(d)):6s} {str(r['solver']['success']):8s} "
          f"{m['bn']:10.3e} {m['bn_max']:10.3e} {m['linked']:<6d} {r['margins']}")
PY
