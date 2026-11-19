#!/bin/bash
# Section 2, step 1: the near-axis state under the paper bounds (EXPERIMENTS.md 2.1 step 1).
#
#   bash paper/experiments/s2_designs/1_near_axis.sh B|F          FIRST ORDER (default; decided 2026-11-19, user)
#   ORDER=2 bash paper/experiments/s2_designs/1_near_axis.sh B|F  fallback: continue the saved second-order state
#
# Decision (2026-11-19, user): try first-order near-axis information only, first. If it works downstream (gate in
# EXPERIMENTS.md 2.1 / README), the second-order machinery is not used. Both write state.{json,npz} + margins.txt.
#
# ORDER=1 -> runs/<D>/1_near_axis/: a COLD first-order start (the recipe's stage 1, near_axis/refs/s1_qa2_z0_s2,
#   with the paper bounds and the design's coil count and iota), run_na2.py with ONLY these flags (all others at
#   their defaults, i.e. off: no second-order rows, no regularizers, no hinge/tilt/planarity options):
#     --nfp 2 --mode z0          QA NFP 2, every hinge on z = 0 by construction
#     --nc 4 | 5                 coils per half period (B | F)
#     --order 1 --iota T         iota target T: B 0.30, F 0.42 (as the saved states)
#     --axis0 1,0.15;0,-0.10 --eta0 0.6 --seed 2     the reference cold start (seeded randomization of axis, eta, coils)
#     --a 0.12 --dpc 0.11952 --dcc 0.05976 --Lmax 3.6 --kmax 16.6667   Gil's QA set at a = 0.12 m
#                                (gil_qa_a0p12.json; penalty rows, wpen 100 default)
#     --emax 6.0                 cap on the first-order elongation of the near-axis cross-section (as the reference)
#     --maxiter 600
#   Objective (run_na2.py header): coil field and field gradient on the axis vs the first-order QS field (B, G rows),
#   iota row, axis-length row; bound rows as penalties.
# ORDER=2 -> runs/<D>/1_near_axis_o2/: the saved second-order state continued (near_axis/cont.py: every saved argument,
#   second order, w1 10, w2 0.01, wgg 0.1, penalty weight 100), with only the bounds overridden. States:
#   B inputs/near_axis/li_qa2_iota0.30 (4 coils/hp, iota 0.30); F inputs/near_axis/nc5_s3 (5 coils/hp, iota 0.42).
# margins.txt: coil margins against gil_qa_a0p12.json at the start and the end, the iota reached, the field fit.
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}
ORDER=${ORDER:-1}
case $D in
  B) NC=4; IOTA=0.30; STATE=li_qa2_iota0.30 ;;
  F) NC=5; IOTA=0.42; STATE=nc5_s3 ;;
  *) echo "design B or F"; exit 1 ;;
esac
NA=$PAPER/near_axis
BOUNDS="--a 0.12 --dpc 0.11952 --dcc 0.05976 --Lmax 3.6 --kmax 16.6667"
if [ "$ORDER" = 1 ]; then
  OUT=$RUNS/$D/1_near_axis
  mkdir -p "$OUT"
  RUN_CWD=$NA run_step "$OUT" $PY run_na2.py --nfp 2 --mode z0 --nc $NC --order 1 --iota $IOTA \
    --axis0 "1,0.15;0,-0.10" --eta0 0.6 --seed 2 $BOUNDS --emax 6.0 --maxiter 600 --out "$OUT/state" || exit 1
else
  OUT=$RUNS/$D/1_near_axis_o2
  mkdir -p "$OUT"
  CMD=$(cd "$NA" && $PY cont.py "$IN/near_axis/$STATE" "$OUT/state" $BOUNDS)
  eval "set -- $CMD"
  RUN_CWD=$NA run_step "$OUT" "$@" || exit 1
fi

$PY - "$OUT/state.json" "$IN/bounds/gil_qa_a0p12.json" <<'PY' | tee "$OUT/margins.txt"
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
