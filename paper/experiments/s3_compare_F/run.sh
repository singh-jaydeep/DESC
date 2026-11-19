#!/bin/bash
# Section 3: planar vs hinged vs free coils at equal bounds on the rebuilt design F, fold-60 rung (EXPERIMENTS.md 3).
#
#   bash paper/experiments/s3_compare_F/run.sh [ARM ...]       ARM in planar hinged free (default all); SEEDS="1 2"
#
# Problem (3.1): F60's final equilibrium (../s2_designs/runs/F60/5_fb14/eq_fb.h5), vacuum, fixed; 5 coils per half
#   period; bounds gil_qa_a0p12.json. Everything identical across arms except the coil class and its own terms:
#   planar  FourierPlanarCoil N 8 (normal pin)
#   hinged  PiecewisePlanarArcCoil B = 2, M 5, every hinge on z = 0, fold <= 60 deg (sides from the start)
#   free    FourierXYZCoil N 8 (phase pin, relative speed within +-0.5)
#   Common: QuadraticFlux LinearGrid(25,25); --current-band 0.5 --maxiter 800 --curv-grid linear --curv-n 300
#   --cc-gap coils --cc-sel 2.5 --cc-k 80000; plasma-coil hard minimum (32 x 32, 513 nodes per coil). Link guard off.
# Starts: inputs/starts/compare_F_rebuilt/s1..s4 (build_starts.sh). 4 seeds per arm.
# Output: runs/<arm>/s<k>/ (stage2.py records). Summary: ../arm_summary.py -> runs/summary.json: best-of-4 per arm with the spread, the
#   recovery R = log(planar/hinged) / log(planar/free), and the plain ratios. Then trace the best of each arm
#   (trace.sh). Design point (not an arm): F60's own polished coils on this equilibrium, from s2.
source "$(dirname "$0")/../common.sh"
# EQ=... STARTS=dir: a prototype on another equilibrium (with DRY=1: the start checks, e.g. the z = 0 snap)
EQ=${EQ:-$EXP/../s2_designs/runs/F60/5_fb14/eq_fb.h5}
[ -f "$EQ" ] || { echo "F60's final equilibrium is missing ($EQ): run s2 first"; exit 1; }
S=${STARTS:-$IN/starts/compare_F_rebuilt}
COMMON="--eq $EQ --bounds $IN/bounds/gil_qa_a0p12.json --vacuum --current-band 0.5 --maxiter 800
--curv-grid linear --curv-n 300 --cc-gap coils --cc-sel 2.5 --cc-k 80000"
for arm in ${*:-planar hinged free}; do
  case $arm in
    hinged) X="--fix-hinge-z 0 --fold-max 60" ;;
    planar | free) X="" ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
  for k in ${SEEDS:-1 2 3 4}; do
    d=$RUNS/$arm/s$k
    run_step "$d" $PY paper/stage2.py $COMMON --start "$S/s$k/$arm.h5" $X --out "$d" $DRYX; [ "${DRY:-0}" = 1 ] || check_result "$d"
    grep -E "^SOLVER|^RESULT" "$d/run.log" 2>/dev/null | cut -c1-250
  done
done
[ "${DRY:-0}" = 1 ] || $PY "$EXP/../arm_summary.py" "$RUNS/summary.json" planar="$RUNS/planar/s*" hinged="$RUNS/hinged/s*" free="$RUNS/free/s*"
