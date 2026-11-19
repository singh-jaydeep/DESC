#!/bin/bash
# Section 3: cold starts of every arm on the REBUILT design F (fold-60 rung), 4 seeds (EXPERIMENTS.md 3.2; seed rule
# decided with the user 2026-11-19: perturbed shapes).
#
#   bash paper/experiments/s3_compare_F/build_starts.sh        (after s2's F60 step 5; CPU, one at a time)
#   EQ=... STARTS=dir   override both (a prototype on another equilibrium, e.g. the poster's F, into a scratch folder)
#   AMP_REL=0.5         perturbation amplitude in units of the plasma's a
#
# Seed k -> STARTS/s<k>/ (default inputs/starts/compare_F_rebuilt), 5 coils per half period, poster make_start.py,
# bounds gil_qa_a0p12.json:
#   planar.h5   k = 1: circles around the axis, r/a 3.4, FourierPlanarCoil N 8 (--rep planar --N 8)
#               k = 2..4: seed 1's circles with a seeded in-plane low-mode shape change (perturb_planar: r_n,
#               |n| <= 3, largest displacement AMP_REL x a)
#   free.h5     FourierXYZCoil N 8 fitted to the seed's planar.h5          (--from-coils --rep xyz --N 8)
#   hinged.h5   two-face arcs fitted to the seed's planar.h5 with both hinges ON z = 0: at each coil's z = 0
#               crossings (../z0_hinges.py -> make_start --rep arc --B 2 --M 5 --hinge-s), flattened, so
#               stage2.py --fix-hinge-z 0 moves them by ~0. (Arcs fitted inboard-outboard, --chord-angle 90, had their
#               hinges up to 12 cm off z = 0 on design F, and the snap broke d_pc to 0.68: LOG.md 2026-11-19.)
#   seed.json, eq.sha256 (the equilibrium the starts were built on: a rebuilt F invalidates them visibly)
# Registered in inputs/MANIFEST.sha256 (only when STARTS is under inputs/).
source "$(dirname "$0")/../common.sh"
EQ=${EQ:-$EXP/../s2_designs/runs/F60/5_fb14/eq_fb.h5}
[ -f "$EQ" ] || { echo "F60's final equilibrium is missing ($EQ): run s2 first"; exit 1; }
B=$IN/bounds/gil_qa_a0p12.json
AMP_REL=${AMP_REL:-0.5}
a=$(minor_radius "$EQ")
ROOT=${STARTS:-$IN/starts/compare_F_rebuilt}
C="--eq $EQ --vacuum --bounds $B"
for k in 1 2 3 4; do
  d=$ROOT/s$k
  mkdir -p "$d"; sha256sum "$EQ" > "$d/eq.sha256"
  amp=$($PY -c "print($AMP_REL * $a if $k > 1 else 0.0)")
  printf '{"r_over_a": 3.4, "a": %s, "amp_rel": %s, "amp_m": %s, "perturb_seed": %s}\n' "$a" \
    "$([ $k = 1 ] && echo 0 || echo $AMP_REL)" "$amp" "$k" > "$d/seed.json"
  if [ $k = 1 ]; then
    make_start "$d/planar.h5" $C --nc 5 --r-over-a 3.4 --rep planar --N 8 || exit 1
  else
    [ -f "$d/planar.h5" ] || perturb_planar "$ROOT/s1/planar.h5" "$d/planar.h5" $k "$amp"
  fi
  make_start "$d/free.h5" $C --from-coils "$d/planar.h5" --rep xyz --N 8
  [ -f "$d/hinged.h5" ] || { make_start "$d/hinged_mixed.h5" $C --from-coils "$d/planar.h5" --rep arc --B 2 --M 5 \
    --hinge-s "$(cd "$REPO" && $PY "$EXP/../z0_hinges.py" "$d/planar.h5" 2>/dev/null)" && flatten "$d/hinged_mixed.h5" "$d/hinged.h5" "$EQ" && rm -f "$d/hinged_mixed.h5" &&
    mv "$d/hinged_mixed.json" "$d/hinged.json" && mv "$d/hinged_mixed.log" "$d/hinged.log"; }
  manifest_add "$d"/seed.json "$d"/eq.sha256 "$d"/*.h5
done
