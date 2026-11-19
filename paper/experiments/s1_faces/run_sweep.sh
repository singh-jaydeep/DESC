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
# Seeds (1.3), folders of inputs/starts/faces/<CFG>_s<k>:
#   QA arcs       0 5 6 7        (r/a 3.2; hinge rotation f = 0, 1/4, 1/2, 3/4)
#   QA planar/mod 0 4 3 8        (r/a 3.2, 3.25, 3.3, 3.35; s8 is new: build_starts.sh)
#   QH arcs       0 3 4 5 6 7 8 9    (r/a 2.5; f = 0, 1/4, 1/2, 3/4, 1/8, 3/8, 5/8, 7/8)
#   QH planar/mod 0 1 2 10 11 12 13 14  (r/a 2.5, 2.4, 2.6 + new 2.3, 2.35, 2.45, 2.55, 2.7: build_starts.sh)
# Each run: stage2.py, then score.py (dense check + B.n metric (i) on 96 x 72, fold_deg_max, corner_deg).
# Output: runs/<CFG>/<class>/<cap>/s<seed>/ (stage2 records + score.json); table: table.py -> runs/faces.csv
# Compute: 360 runs, ~70 A100-h at RR-02's rate; where it runs is NOT YET DECIDED (see README). This script runs
#   one job at a time locally under the 12 GB cap; a finished run (DONE) is skipped.
source "$(dirname "$0")/../common.sh"

seeds() {  # seeds CFG CLASS
  case $1/$2 in
    QA/planar1 | QA/modular) echo "0 4 3 8" ;;
    QA/*) echo "0 5 6 7" ;;
    QH/planar1 | QH/modular) echo "0 1 2 10 11 12 13 14" ;;
    QH/*) echo "0 3 4 5 6 7 8 9" ;;
  esac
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
      for s in $(seeds $cfg $cls); do
        [[ -n "${SEEDS:-}" && " $SEEDS " != *" $s "* ]] && continue
        start=$IN/starts/faces/${cfg}_s$s/$cls.h5
        d=$RUNS/$cfg/$cls/$capdir/s$s
        [ -f "$start" ] || { echo "=== MISSING start $start (build_starts.sh)"; continue; }
        run_step "$d" $PY paper/stage2.py --eq precise_$cfg --bounds "$BND" --start "$start" --out "$d" \
          --vacuum --current-band 0.5 --maxiter $maxiter --curv-grid linear --curv-n 300 --eval-mn 25,25 \
          --field-n 50 --cc-gap coils --cc-sel 2.5 --cc-k 80000 $x
        grep -E "^SOLVER|^RESULT" "$d/run.log" 2>/dev/null | cut -c1-250
        [ -f "$d/result.h5" ] && [ ! -f "$d/score.json" ] &&
          systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 $PY "$EXP/score.py" "$d/result.h5" precise_$cfg "$BND" "$d/score.json" \
            > "$d/score.log" 2>&1
        tail -1 "$d/score.log" 2>/dev/null | cut -c1-250
      done
    done
  done
done
echo "=== faces sweep done $(date +%T)"
