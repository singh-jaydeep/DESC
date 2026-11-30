#!/bin/bash
# Section 2, after step 2: repair the LAST free-boundary shell's boundary, then re-score (EXPERIMENTS.md 2.1 gate).
#
#   bash paper/experiments/s2_designs/2c_final_repair.sh B|F
#
# Why: score_fb.py --repair runs paper/lib/bdry_repair BEFORE each shell, so the surface the last shell (k = 12)
# leaves is never checked. On 2026-11-30 both were creased (lib/bdry_repair health: area element min/median >= 0.30,
# max principal curvature <= 300 /m, sqrt(g) min/median > 0.05 at rho .8/.95/1): B 0.066 / 1169 /m / edge +0.02,
# F 0.004 / 3.2e5 /m / edge -0.02. A crease is in the poloidal angle, not the surface (memory: refit the boundary
# angle; interior re-solves do not fix it), and step 3 starts from this equilibrium.
#   1. repair(eq_fb.h5): chordal re-labelling of the rho = 1 surface + interior re-solve (lib/bdry_repair/core.py)
#      -> runs/<D>/2c_final_repair/eq_fb.h5 (+ repair.json: surface moved, health before/after)
#   2. free_boundary.py eq_fb.h5 coils_flat.h5 --shells none --bounds gil_qa_a0p12.json: scores only (A, Boozer QS at
#      rho .25/.5/.75/1, iota, B.n, negative sqrt(g) fraction, dense coil check), no further solve.
# For the gate scores only: step 3 reads 2_fb12/ and repairs its own start (single_stage.py --repair-steps).
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}
FB=$RUNS/$D/2_fb12
OUT=$RUNS/$D/2c_final_repair
mkdir -p "$OUT"
run_step "$OUT/repair" $PY - "$FB/eq_fb.h5" "$OUT/eq_fb.h5" <<'PY' || exit 1
import json, sys, os
sys.path.insert(0, os.path.join(os.getcwd(), "paper", "lib"))
import device; device.setup(default="gpu")
from desc.io import load
from bdry_repair.core import repair
eq = load(sys.argv[1])
new, info = repair(eq)
new.save(sys.argv[2])
json.dump(info, open(os.path.join(os.path.dirname(sys.argv[2]), "repair.json"), "w"), indent=1, default=str)
PY
run_step "$OUT/score" $PY paper/free_boundary.py "$OUT/eq_fb.h5" "$FB/coils_flat.h5" "$OUT/score" --shells none \
  --bounds "$IN/bounds/gil_qa_a0p12.json" --no-poincare
