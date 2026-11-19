#!/bin/bash
# Section 1: faces sweep, field error vs number of planar faces per coil (EXPERIMENTS.md section 1; it governs).
#
#   bash paper/experiments/s1_faces/run_sweep.sh [CFG ...]          CFG in QA QH (default both)
#   CLASSES="arc4 arc5"  CAPS="nocap 60"  SEEDS="0 5"  bash ...     restrict the sweep (any combination)
#
# Problem (1.2): precise_QA / precise_QH (desc.examples, vacuum, fixed), 4 coils per half period. Classes:
#   planar1  FourierPlanarCoil N 8
#   arc2..8  PiecewisePlanarArcCoil B = 2..8, M 5, free hinges (no height, tilt or fold terms)
#   modular  FourierXYZCoil N 8, phase pin + relative speed within +-0.5 of the mean (the smooth-coil floor)
# Objective QuadraticFlux on LinearGrid(25,25), coil field only (Biot-Savart GL 24 per arc; LinearGrid(N=50)).
# Hard constraints: bounds inputs/bounds/faces_precise_<CFG>.json (Gil's QA set on QA, QH set on QH), |kappa| on
#   LinearGrid(N=300), d_cc rows (--cc-gap coils --cc-sel 2.5 --cc-k 80000), d_pc hard minimum (32 x 32, 513
#   nodes per coil; the default), sum of currents fixed, each current within 1 -+ 0.5 of the mean, and for arcs the
#   turning-angle cap per hinge (HingeTurningAngle) in CAP.
# Solver (1.4): lsq-auglag-composite, section 0 defaults, --maxiter 800 (QA) / 1600 (QH). Link guard off.
# Design matrix (1.8): arcs = seeds x caps {nocap, 90, 60, 30} deg; planar1 and modular = seeds only (nocap).
# Seeds (1.3; perturbed shapes, decided 2026-11-19): inputs/starts/faces_pert/<CFG>_s<k>/, QA k = 0..3, QH
#   k = 0..7, the same seeds for every class. s0 = the base circles (r/a 3.2 QA, 2.5 QH); k >= 1 = those circles
#   with a seeded in-plane low-mode shape perturbation; every class of a seed is fitted from that seed's planar1,
#   arcs with the seed's hinge rotation (build_starts.sh, seed.json in each folder).
# Each run: stage2.py, then score_coils.py (dense check + B.n metric (i) on 96 x 72, fold_deg_max, corner_deg).
# Output: runs/<CFG>/<class>/<cap>/s<seed>/ (stage2 records + score.json); table: table.py -> runs/faces.csv
# Compute: 360 runs, ~70 A100-h at RR-02's rate; where it runs is NOT YET DECIDED (see README). This script runs
#   one job at a time locally under the 12 GB cap; a finished run (DONE) is skipped.
source "$(dirname "$0")/../common.sh"

seeds() {  # seeds CFG
  [ "$1" = QA ] && echo "0 1 2 3" || echo "0 1 2 3 4 5 6 7"
}

for cfg in ${*:-QA QH}; do
  maxiter=$([ "$cfg" = QH ] && echo 1600 || echo 800)
  BND=$IN/bounds/faces_precise_$cfg.json
  for cls in ${CLASSES:-planar1 arc2 arc3 arc4 arc5 arc6 arc7 arc8 modular}; do
    caps=$([[ $cls == arc* ]] && echo "${CAPS:-nocap 90 60 30}" || echo nocap)
    for cap in $caps; do
      [[ $cls != arc* && $cap != nocap ]] && continue
      capdir=$([ "$cap" = nocap ] && echo nocap || echo turn$cap)
      x=$([ "$cap" = nocap ] && echo "" || echo "--turn-max $cap")
      for s in $(seeds $cfg); do
        [[ -n "${SEEDS:-}" && " $SEEDS " != *" $s "* ]] && continue
        start=$IN/starts/faces_pert/${cfg}_s$s/$cls.h5
        d=$RUNS/$cfg/$cls/$capdir/s$s
        [ -f "$start" ] || { echo "=== MISSING start $start (build_starts.sh)"; continue; }
        run_step "$d" $PY paper/stage2.py --eq precise_$cfg --bounds "$BND" --start "$start" --out "$d" \
          --vacuum --current-band 0.5 --maxiter $maxiter --curv-grid linear --curv-n 300 --eval-mn 25,25 \
          --field-n 50 --cc-gap coils --cc-sel 2.5 --cc-k 80000 $x $DRYX
        grep -E "^SOLVER|^RESULT" "$d/run.log" 2>/dev/null | cut -c1-250
        [ -f "$d/result.h5" ] && [ ! -f "$d/score.json" ] &&
          systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY "$EXP/../score_coils.py" "$d/result.h5" precise_$cfg "$BND" "$d/score.json" \
            > "$d/score.log" 2>&1
        tail -1 "$d/score.log" 2>/dev/null | cut -c1-250
      done
    done
  done
done
echo "=== faces sweep done $(date +%T)"
