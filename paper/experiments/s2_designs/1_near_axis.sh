#!/bin/bash
# s2 step 1: the near-axis start, coils and a quasisymmetric near-axis field optimized together
# (EXPERIMENTS.md 2.1 step 1).
#
#   bash paper/experiments/s2_designs/1_near_axis.sh B|F            first order, a cold start (the default; decided
#                                                                   2026-11-19: first order first)
#   ORDER=2 bash paper/experiments/s2_designs/1_near_axis.sh B|F    VARIANT, the fallback: continue a saved
#                                                                   second-order state under the paper bounds
#
# Writes    runs/<D>/1_near_axis/      (ORDER=2: runs/<D>/1_near_axis_o2/)   state.{json,npz}, margins.txt
# Runs on   CPU, 7-10 min
#
# The problem (code/near_axis/run_na2.py, after Giuliani et al. 2022): least squares on the axis shape, eta_bar and the coils.
#   Rows: the coils' B and grad B on the axis vs the first-order QS field; iota vs its target; axis length 2 pi.
#   Coil bounds are PENALTY rows (weight 100), measured at the polyline nodes (80 segments per arc).
#   Hinges on z = 0 by construction (--mode z0).
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}

# ---- settings ----
case $D in
  B) NC=4; IOTA=0.30; SAVED=li_qa2_iota0.30 ;;     # coils per half period, on-axis iota target, ORDER=2's state
  F) NC=5; IOTA=0.42; SAVED=nc5_s3 ;;
  *) echo "design B or F"; exit 1 ;;
esac
# the paper bounds (gil_qa_a0p12.json: Gil's QA set at a = 0.12 m), as run_na2.py flags
BOUNDS=(--a 0.12 --dpc 0.11952 --dcc 0.05976 --Lmax 3.6 --kmax 16.6667)
NA=$TOOLS/near_axis                                 # run_na2.py and cont.py run from their own folder

if [ "${ORDER:-1}" = 1 ]; then
  OUT=$RUNS/$D/1_near_axis
  ARGS=(
    --nfp 2 --mode z0 --nc $NC                      # QA NFP 2; every hinge on z = 0
    --order 1 --iota $IOTA                          # first order only
    --axis0 "1,0.15;0,-0.10" --eta0 0.6 --seed 2    # the reference cold start (seeded axis, eta_bar, coils)
    "${BOUNDS[@]}"
    --emax 6.0                                      # cap on the cross-section's first-order elongation
    --maxiter 600
    --out "$OUT/state"
  )
  RUN_CWD=$NA run_step "$OUT" $PY "$CODE/near_axis/run_na2.py" "${ARGS[@]}" || exit 1
else
  # VARIANT ORDER=2: cont.py prints the run_na2.py command that continues inputs/near_axis/<SAVED> with every saved
  # argument (second order: w1 10, w2 0.01, wgg 0.1) and only the bounds replaced
  OUT=$RUNS/$D/1_near_axis_o2
  mkdir -p "$OUT"
  CMD=$(cd "$NA" && $PY cont.py "$INPUTS/near_axis/$SAVED" "$OUT/state" "${BOUNDS[@]}")
  eval "set -- $CMD"
  RUN_CWD=$NA run_step "$OUT" "$@" || exit 1
fi

# margins: value / bound at the start and the end (d_pc to the near-axis surface r = a, an estimate)
$PY - "$OUT/state.json" "$INPUTS/bounds/gil_qa_a0p12.json" <<'PY' | tee "$OUT/margins.txt"
import json, sys
r, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
print("coil margins value/bound (d_pc, d_cc need >= 1; L, kappa <= 1), bounds gil_qa_a0p12.json")
print("(d_pc is measured to the near-axis surface r = a: an estimate of the plasma clearance)")
for tag in ("init", "final"):
    i = r[tag]
    print(f"{tag:5s}  d_pc {i['min_dpc'] / b['d_pc']:.3f}  d_cc {i['min_dcc'] / b['d_cc']:.3f}  "
          f"kappa {i['max_kappa'] / b['kappa']:.3f}  L {max(i['Lcoil']) / b['L']:.3f}  "
          f"iota {i['iota']:.4f}  max_dB {i['max_dB']:.3e}  max_dG_rel {i['max_dG_rel']:.3e}  "
          f"elong {i['max_elong']:.2f}  active bounds {i['n_active_bounds']}")
print("status:", r["final"].get("status"), " nit:", r["final"].get("nit"), " order:", r["args"]["order"])
PY
