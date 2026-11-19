#!/bin/bash
# Section 4: starts of every arm, 4 seeds (EXPERIMENTS.md 4.4; seed rule decided with the user 2026-11-19: perturbed
# shapes), into inputs/starts/jorge/s<k>/.
#
#   bash paper/experiments/s4_jorge/build_starts.sh          (CPU, one at a time)
#   AMP_REL=0.5   perturbation amplitude in units of the plasma's a
#
# Per seed, on jorge_vac.h5, 12 coils per half period, poster make_start.py, bounds gil_jorge_L40.json:
#   planar.h5   k = 1: the poster's circles, r/a 3.6 (J_planar_r3.6.h5: make_start --nc 12 --r-over-a 3.6
#               --rep planar --N 8), so the poster's R0 lineage is seed 1
#               k = 2..4: seed 1's circles with a seeded in-plane low-mode shape change (perturb_planar: r_n,
#               |n| <= 3, largest displacement AMP_REL x a)
#   hinged.h5   k = 1: the poster's J_arc90.h5; k >= 2: two-face arcs fitted to the seed's planar.h5, hinges
#               inboard-outboard (--rep arc --B 2 --M 5 --chord-angle 90), flattened (lens starts broke L by 8-56%
#               on Jorge, so arcs are fitted)
#   free.h5     FourierXYZCoil N 8 fitted to the seed's planar.h5              (--from-coils --rep xyz --N 8)
#   seed.json; score_<arm>.json (the dense check against gil_jorge_L40.json, ../../lib/dense_check.py)
# Every start must be unlinked; feasibility is reported (the AL starts from infeasible points).
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
AMP_REL=${AMP_REL:-0.5}
a=$(minor_radius "$EQ")
C="--eq $EQ --vacuum --bounds $BND"
for k in 1 2 3 4; do
  d=$ST/s$k
  mkdir -p "$d"
  amp=$($PY -c "print($AMP_REL * $a if $k > 1 else 0.0)")
  printf '{"r_over_a": 3.6, "a": %s, "amp_rel": %s, "amp_m": %s, "perturb_seed": %s}\n' "$a" \
    "$([ $k = 1 ] && echo 0 || echo $AMP_REL)" "$amp" "$k" > "$d/seed.json"
  if [ $k = 1 ]; then
    [ -f "$d/planar.h5" ] || cp "$ST/J_planar_r3.6.h5" "$d/planar.h5"
    [ -f "$d/hinged.h5" ] || cp "$ST/J_arc90.h5" "$d/hinged.h5"
  else
    [ -f "$d/planar.h5" ] || perturb_planar "$ST/s1/planar.h5" "$d/planar.h5" $k "$amp"
    [ -f "$d/hinged.h5" ] || { make_start "$d/hinged_mixed.h5" $C --from-coils "$d/planar.h5" --rep arc --B 2 \
      --M 5 --chord-angle 90 && flatten "$d/hinged_mixed.h5" "$d/hinged.h5" "$EQ" && rm -f "$d/hinged_mixed.h5" &&
      mv "$d/hinged_mixed.json" "$d/hinged.json" && mv "$d/hinged_mixed.log" "$d/hinged.log"; }
  fi
  make_start "$d/free.h5" $C --from-coils "$d/planar.h5" --rep xyz --N 8
  for arm in planar hinged free; do
    [ -f "$d/score_$arm.json" ] || (cd "$REPO" && $PY "$EXP/../score_coils.py" "$d/$arm.h5" "$EQ" "$BND" \
      "$d/score_$arm.json" 2>/dev/null | tail -1 | sed "s|.*/starts/||" | cut -c1-200)
  done
  manifest_add "$d"/seed.json "$d"/*.h5
done
