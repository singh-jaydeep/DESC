#!/bin/bash
# Section 1: the faces-sweep starts, one folder per seed, every class of a seed from the same coils
# (EXPERIMENTS.md 1.3; seed rule decided with the user 2026-11-19: perturbed shapes).
#
#   bash paper/experiments/s1_faces/build_starts.sh [QA] [QH]       (CPU, one process at a time)
#   AMP_REL=0.5 ...    perturbation amplitude in units of the plasma's a (default below)
#
# Seed k of config CFG -> inputs/starts/faces_pert/<CFG>_s<k>/:
#   planar1.h5   k = 0: the base circles (inputs/starts/faces/<CFG>_s0/planar1.h5: 4 circles per half period around
#                the axis, r/a 3.2 QA / 2.5 QH, FourierPlanarCoil N 8, the poster's make_start).
#                k >= 1: those circles with an in-plane, low-mode shape perturbation: ../perturb_coils.py
#                --params r_n --modes 3 --seed k --amp AMP_REL x a (every unique coil's r_n, modes |n| <= 3, along
#                one seeded random direction; the largest point displacement is exactly the amplitude; the coils
#                stay in their planes, so neighbours do not swing into each other)
#   modular.h5   FourierXYZCoil N 8 fitted to planar1 (make_start --from-coils --rep xyz --N 8)
#   arc<B>.h5    B = 2..8: PiecewisePlanarArcCoil fitted to planar1 (chord fit, M 5), hinges at equal parameter
#                intervals from s = f/B of a turn, f the seed's hinge rotation (QA k = 0..3: 0, 1/4, 1/2, 3/4;
#                QH k = 0..7: 0, 1/4, 1/2, 3/4, 1/8, 3/8, 5/8, 7/8), flattened to one CoilSet
#   seed.json    {r_over_a, amp_rel, amp_m, perturb_seed, hinge_phase}
#   score_<class>.json  the start's dense check (../score_coils.py, faces_precise_<CFG>.json). Starts need only be unlinked;
#                feasibility is reported (the AL starts from infeasible points)
# Registered in inputs/MANIFEST.sha256. Figures: plot.sh.
source "$(dirname "$0")/../common.sh"
AMP_REL=${AMP_REL:-0.5}
declare -A A=([QA]=0.171778 [QH]=0.124334) R=([QA]=3.2 [QH]=2.5) N=([QA]=4 [QH]=8)
PHASES=(0 0.25 0.5 0.75 0.125 0.375 0.625 0.875)

for cfg in ${*:-QA QH}; do
  B=$IN/bounds/faces_precise_$cfg.json
  for ((k = 0; k < N[$cfg]; k++)); do
    d=$IN/starts/faces_pert/${cfg}_s$k
    f=${PHASES[$k]}
    amp=$($PY -c "print($AMP_REL * ${A[$cfg]} if $k else 0.0)")
    mkdir -p "$d"
    printf '{"r_over_a": %s, "amp_rel": %s, "amp_m": %s, "perturb_seed": %s, "hinge_phase": %s}\n' \
      "${R[$cfg]}" "$([ $k = 0 ] && echo 0 || echo $AMP_REL)" "$amp" "$k" "$f" > "$d/seed.json"
    if [ ! -f "$d/planar1.h5" ]; then
      if [ $k = 0 ]; then   # the base circles and every class fitted from them (hinge rotation 0) exist already
        for cls in planar1 modular arc2 arc3 arc4 arc5 arc6 arc7 arc8; do
          cp "$IN/starts/faces/${cfg}_s0/$cls.h5" "$d/$cls.h5"
        done
      else
        (cd "$REPO" && $PY "$EXP/../perturb_coils.py" "$IN/starts/faces/${cfg}_s0/planar1.h5" "$d/planar1.h5" \
          --params r_n --modes 3 --seed $k --amp "$amp") > "$d/planar1.log" 2>&1
      fi
    fi
    C="--eq precise_$cfg --vacuum --bounds $B --from-coils $d/planar1.h5"
    make_start "$d/modular.h5" $C --rep xyz --N 8
    for b in 2 3 4 5 6 7 8; do
      [ -f "$d/arc$b.h5" ] && continue
      ph=$($PY -c "print($f / $b)")
      make_start "$d/arc${b}_mixed.h5" $C --rep arc --B $b --M 5 --hinges phase --phase "$ph" &&
        flatten "$d/arc${b}_mixed.h5" "$d/arc$b.h5" precise_$cfg && rm -f "$d/arc${b}_mixed.h5" &&
        mv "$d/arc${b}_mixed.json" "$d/arc$b.json" && mv "$d/arc${b}_mixed.log" "$d/arc$b.log"
    done
    for cls in planar1 modular arc2 arc3 arc4 arc5 arc6 arc7 arc8; do
      [ -f "$d/score_$cls.json" ] || (cd "$REPO" && $PY "$EXP/../score_coils.py" "$d/$cls.h5" precise_$cfg "$B" \
        "$d/score_$cls.json" 2>/dev/null | tail -1 | sed "s|.*/faces_pert/||" | cut -c1-200)
    done
    manifest_add "$d"/seed.json "$d"/*.h5
  done
done
