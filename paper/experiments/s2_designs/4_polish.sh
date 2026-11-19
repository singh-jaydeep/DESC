#!/bin/bash
# Section 2, step 4: stage-2 polish on the single stage's own equilibrium, best of 3 (EXPERIMENTS.md 2.1 step 4,
# 2.2.6, settings 2.3). Restores hard coil feasibility.
#
#   bash paper/experiments/s2_designs/4_polish.sh B|F [SS_VARIANT]          one rung: B, or F60
#   FOLD=45 FROM=<rung dir> EQ=<eq.h5> bash ... F                          F's 45 / 30 rungs (2.2.2), see README
#
# stage2.py (lsq-auglag-composite, every bound hard; section 0 defaults): QuadraticFlux on the fixed boundary,
#   LinearGrid(25,25); bounds gil_qa_a0p12.json; --vacuum --fix-hinge-z 0 [--fold-max 60 F] --current-band 0.5
#   --maxiter 800 --curv-grid linear --curv-n 300 --cc-gap coils --cc-sel 2.5 --cc-k 80000; plasma-coil hard
#   minimum on LinearGrid(32,32) (default --pc-mode min, 513 nodes per coil). No bound back-offs.
# Three starts (each its own folder):
#   jac    x_scale "jac" (the default)
#   ones   --options '{"x_scale": 1.0}'           (8a: the two basins were chosen by x_scale)
#   pert   the start's hinge/face parameters perturbed by ~1 mm: NOT YET BUILT (see README to-dos); until then
#          the third start is skipped
# Input:  runs/<D>/3_single_stage/<SS_VARIANT>/{eq_k6.h5, coils_k6.h5}
# Output: runs/<D|F60|F45|F30>/4_polish/{jac,ones,pert}/ (stage2.py records: cmd.txt, run.log, outer.json,
#         result.h5, result.json)
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}; V=${2:-base}
case $D in
  B) RUNG=B; X="" ;;
  F) RUNG=F${FOLD:-60}; X="--fold-max ${FOLD:-60}" ;;
  *) echo "design B or F"; exit 1 ;;
esac
SS=$RUNS/$D/3_single_stage/$V
EQ=${EQ:-$SS/eq_k6.h5}
START=${FROM:-$SS/coils_k6.h5}
BASE="--eq $EQ --start $START --bounds $IN/bounds/gil_qa_a0p12.json --vacuum --fix-hinge-z 0 $X
--current-band 0.5 --maxiter 800 --curv-grid linear --curv-n 300 --cc-gap coils --cc-sel 2.5 --cc-k 80000"
OUT=$RUNS/$RUNG/4_polish
run_step "$OUT/jac" $PY paper/stage2.py $BASE --out "$OUT/jac"
run_step "$OUT/ones" $PY paper/stage2.py $BASE --options '{"x_scale": 1.0}' --out "$OUT/ones"
$PY - "$OUT" <<'PY'
import glob, json, os, sys
print(f"{'start':6s} {'success':8s} {'bn_mean':>10s} {'bn_max':>10s} {'linked':6s} margins (value/bound)")
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*", "result.json"))):
    r = json.load(open(d)); m = r["result"]
    print(f"{os.path.basename(os.path.dirname(d)):6s} {str(r['solver']['success']):8s} "
          f"{m['bn']:10.3e} {m['bn_max']:10.3e} {m['linked']:<6d} {r['margins']}")
PY
