#!/bin/bash
# Section 2, step 1: the saved near-axis state continued once under the paper bounds (EXPERIMENTS.md 2.1 step 1).
#
#   bash paper/experiments/s2_designs/1_near_axis.sh B|F        (CPU, minutes)
#
# Problem: near_axis/run_na2.py (lsq_composite, secant) on axis + eta_bar + folded two-arc coils, second order,
#   every other argument from the saved state's json["args"] (near_axis/cont.py), overriding only the coil bounds:
#   Gil's QA set at a = 0.12 m (inputs/bounds/gil_qa_a0p12.json, confirmed 2026-11-19), as PENALTY rows (wpen 100):
#     --a 0.12 (radius of the near-axis surface the plasma-coil clearance is measured on = the plasma placement
#     of step 2)  --dpc 0.11952  --dcc 0.05976  --Lmax 3.6  --kmax 16.6667
# Starts: B inputs/near_axis/li_qa2_iota0.30 (4 coils/hp, iota target 0.30)
#         F inputs/near_axis/nc5_s3          (5 coils/hp, iota target 0.42, z = 0 hinges, no fold term)
# Output: runs/<D>/1_near_axis/state.{json,npz} (run_na2's init + final info: min_dpc, min_dcc, max_kappa, Lcoil)
#         runs/<D>/1_near_axis/margins.txt (coil margins before and after, against gil_qa_a0p12.json)
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}
case $D in
  B) STATE=li_qa2_iota0.30 ;;
  F) STATE=nc5_s3 ;;
  *) echo "design B or F"; exit 1 ;;
esac
OUT=$RUNS/$D/1_near_axis
NA=$PAPER/near_axis
mkdir -p "$OUT"
CMD=$(cd "$NA" && $PY cont.py "$IN/near_axis/$STATE" "$OUT/state" \
  --a 0.12 --dpc 0.11952 --dcc 0.05976 --Lmax 3.6 --kmax 16.6667)
eval "set -- $CMD"
RUN_CWD=$NA run_step "$OUT" "$@" || exit 1

$PY - "$OUT/state.json" "$IN/bounds/gil_qa_a0p12.json" <<'PY' | tee "$OUT/margins.txt"
import json, sys
r, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
print("coil margins value/bound (d_pc, d_cc need >= 1; L, kappa <= 1), bounds gil_qa_a0p12.json")
for tag in ("init", "final"):
    i = r[tag]
    print(f"{tag:5s}  d_pc {i['min_dpc'] / b['d_pc']:.3f}  d_cc {i['min_dcc'] / b['d_cc']:.3f}  "
          f"kappa {i['max_kappa'] / b['kappa']:.3f}  L {max(i['Lcoil']) / b['L']:.3f}  "
          f"iota {i['iota']:.4f}  max_dB {i['max_dB']:.3e}  cost {i['cost']:.4e}  active bounds {i['n_active_bounds']}")
print("status:", r["final"].get("status"), " nit:", r["final"].get("nit"))
PY
