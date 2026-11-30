#!/bin/bash
# s3: cold starts of every arm on the rebuilt design F (fold-60 rung), 4 seeds (EXPERIMENTS.md 3.2; seeds =
# perturbed shapes, decided 2026-11-19).
#
#   bash paper/experiments/s3_compare_F/build_starts.sh               after s2's F60 step 5; CPU, one at a time
#   EQ=<eq.h5> STARTS=<dir> bash ...                                   VARIANT: a prototype on another equilibrium
#
# Writes    inputs/starts/compare_F_rebuilt/s<k>/   planar.h5, free.h5, hinged.h5, seed.json, eq.sha256 (the
#           equilibrium they were built on: a rebuilt F invalidates them visibly); registered in MANIFEST.sha256
source "$(dirname "$0")/../common.sh"

# ---- settings ----
EQ=${EQ:-$HERE/../s2_designs/runs/F60/5_fb14/eq_fb.h5}
[ -f "$EQ" ] || { echo "F60's final equilibrium is missing ($EQ): run s2 first"; exit 1; }
ROOT=${STARTS:-$INPUTS/starts/compare_F_rebuilt}
BOUNDS=$INPUTS/bounds/gil_qa_a0p12.json
AMP_REL=${AMP_REL:-0.5}                    # perturbation: largest displacement, in units of the plasma's a
A=$(minor_radius "$EQ")
FIT="--eq $EQ --vacuum --bounds $BOUNDS"

for k in 1 2 3 4; do
  D=$ROOT/s$k
  mkdir -p "$D"; sha256sum "$EQ" > "$D/eq.sha256"
  AMP=$($PY -c "print($AMP_REL * $A if $k > 1 else 0.0)")
  printf '{"r_over_a": 3.4, "a": %s, "amp_rel": %s, "amp_m": %s, "perturb_seed": %s}\n' "$A" \
    "$([ $k = 1 ] && echo 0 || echo $AMP_REL)" "$AMP" "$k" > "$D/seed.json"

  # 1. planar: seed 1 = 5 circles per half period around the axis, r/a 3.4, FourierPlanarCoil N 8;
  #    seeds 2-4 = seed 1's circles with an in-plane low-mode shape change, largest displacement AMP
  if [ $k = 1 ]; then
    make_start "$D/planar.h5" $FIT --nc 5 --r-over-a 3.4 --rep planar --N 8 || exit 1
  else
    [ -f "$D/planar.h5" ] || perturb_planar "$ROOT/s1/planar.h5" "$D/planar.h5" $k "$AMP"
  fi

  # 2. free: FourierXYZCoil N 8 fitted to the seed's planar coils
  make_start "$D/free.h5" $FIT --from-coils "$D/planar.h5" --rep xyz --N 8

  # 3. hinged: two-face arcs fitted to the planar coils, both hinges at each coil's z = 0 crossings
  #    (code/z0_hinges.py), so --fix-hinge-z 0 moves them by ~0 (LOG.md 2026-11-19), flattened
  if [ ! -f "$D/hinged.h5" ]; then
    HS=$(cd "$REPO" && $PY "$CODE/z0_hinges.py" "$D/planar.h5" 2>/dev/null)
    make_start "$D/hinged_mixed.h5" $FIT --from-coils "$D/planar.h5" --rep arc --B 2 --M 5 --hinge-s "$HS" &&
      flatten "$D/hinged_mixed.h5" "$D/hinged.h5" "$EQ" && rm -f "$D/hinged_mixed.h5" &&
      mv "$D/hinged_mixed.json" "$D/hinged.json" && mv "$D/hinged_mixed.log" "$D/hinged.log"
  fi
  manifest_add "$D"/seed.json "$D"/eq.sha256 "$D"/*.h5
done
