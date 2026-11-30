#!/bin/bash
# s4: the starts of every arm, 4 seeds (EXPERIMENTS.md 4.4; seeds = perturbed shapes, decided 2026-11-19).
#
#   bash paper/experiments/s4_jorge/build_starts.sh          (CPU, one at a time)
#
# Writes    inputs/starts/jorge/s<k>/   planar.h5, hinged.h5, free.h5, seed.json, score_<arm>.json (dense check);
#           registered in MANIFEST.sha256. Every start must be unlinked; feasibility is reported.
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"

# ---- settings ----
AMP_REL=${AMP_REL:-0.5}                     # perturbation: largest displacement, in units of the plasma's a
A=$(minor_radius "$EQ")
FIT="--eq $EQ --vacuum --bounds $BOUNDS"

for k in 1 2 3 4; do
  D=$STARTS/s$k
  mkdir -p "$D"
  AMP=$($PY -c "print($AMP_REL * $A if $k > 1 else 0.0)")
  printf '{"r_over_a": 3.6, "a": %s, "amp_rel": %s, "amp_m": %s, "perturb_seed": %s}\n' "$A" \
    "$([ $k = 1 ] && echo 0 || echo $AMP_REL)" "$AMP" "$k" > "$D/seed.json"

  if [ $k = 1 ]; then
    # seed 1 = the poster's starts, so the poster's R0 lineage is seed 1: circles r/a 3.6 (12 per half period,
    # FourierPlanarCoil N 8) and its inboard-outboard two-face arcs
    [ -f "$D/planar.h5" ] || cp "$STARTS/J_planar_r3.6.h5" "$D/planar.h5"
    [ -f "$D/hinged.h5" ] || cp "$STARTS/J_arc90.h5" "$D/hinged.h5"
  else
    # seeds 2-4: seed 1's circles with an in-plane low-mode shape change, largest displacement AMP; hinged = two-face
    # arcs fitted to them, hinges inboard-outboard (--chord-angle 90), flattened
    [ -f "$D/planar.h5" ] || perturb_planar "$STARTS/s1/planar.h5" "$D/planar.h5" $k "$AMP"
    if [ ! -f "$D/hinged.h5" ]; then
      make_start "$D/hinged_mixed.h5" $FIT --from-coils "$D/planar.h5" --rep arc --B 2 --M 5 --chord-angle 90 &&
        flatten "$D/hinged_mixed.h5" "$D/hinged.h5" "$EQ" && rm -f "$D/hinged_mixed.h5" &&
        mv "$D/hinged_mixed.json" "$D/hinged.json" && mv "$D/hinged_mixed.log" "$D/hinged.log"
    fi
  fi
  # free: FourierXYZCoil N 8 fitted to the seed's planar coils
  make_start "$D/free.h5" $FIT --from-coils "$D/planar.h5" --rep xyz --N 8

  for ARM in planar hinged free; do
    [ -f "$D/score_$ARM.json" ] || score_start "$D/$ARM.h5" "$EQ" "$BOUNDS" "$D/score_$ARM.json"
  done
  manifest_add "$D"/seed.json "$D"/*.h5
done
