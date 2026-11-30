#!/bin/bash
# s2, gate after step 2: repair the LAST free-boundary shell's boundary angle, then re-score (EXPERIMENTS.md 2.1).
#
#   bash paper/experiments/s2_designs/2c_final_repair.sh B|F
#
# Reads     runs/<D>/2_fb12/{eq_fb.h5, coils_flat.h5}
# Writes    runs/<D>/2c_final_repair/   eq_fb.h5 + repair.json (repair/), score/score.json
# Runs on   GPU, minutes (cloud job s2_gate_<D>)
#
# Why: step 2 repairs before each shell, never after the last; on 2026-11-30 both final boundaries were creased.
# The scores are for the gate only: step 3 repairs its own start.
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}

# ---- settings ----
FB=$RESULTS/$D/2_fb12
OUT=$RUNS/$D/2c_final_repair

# 1. repair: chordal relabelling of the rho = 1 surface + interior re-solve (code/bdry_repair/core.py)
run_step "$OUT/repair" $PY - "$FB/eq_fb.h5" "$OUT/eq_fb.h5" "$TOOLS/lib" <<'PY' || exit 1
import json, sys, os
sys.path.insert(0, sys.argv[3])
import device; device.setup(default="gpu")
from desc.io import load
from bdry_repair.core import repair
new, info = repair(load(sys.argv[1]))
new.save(sys.argv[2])
json.dump(info, open(os.path.join(os.path.dirname(sys.argv[2]), "repair.json"), "w"), indent=1, default=str)
PY

# 2. scores only, no further solve: A, Boozer QS at rho .25/.5/.75/1, iota, B.n, negative sqrt(g), dense coil check
ARGS=(
  "$OUT/eq_fb.h5" "$FB/coils_flat.h5" "$OUT/score"
  --shells none --no-poincare
  --bounds "$INPUTS/bounds/gil_qa_a0p12.json"
)
run_step "$OUT/score" $PY "$CODE/free_boundary.py" "${ARGS[@]}"
