#!/bin/bash
# Section 4: starts of every arm, 4 seeds at r/a 3.4, 3.5, 3.6, 3.7 (EXPERIMENTS.md 4.4), into inputs/starts/jorge/.
#
#   bash paper/experiments/s4_jorge/build_starts.sh          (CPU, one at a time)
#
# Per seed, poster make_start.py on jorge_vac.h5, 12 coils per half period, bounds gil_jorge_L40.json:
#   planar.h5   circles -> FourierPlanarCoil N 8                      (--nc 12 --r-over-a R --rep planar --N 8)
#   hinged.h5   two-face arcs fitted to those circles, hinges inboard-outboard (--rep arc --B 2 --M 5
#               --chord-angle 90), flattened (lens starts broke L by 8-56% on Jorge, so arcs are fitted to circles)
#   free.h5     FourierXYZCoil N 8 from the same circles               (--rep xyz --N 8)
# s3 (r/a 3.6) reuses the poster-era J_planar_r3.6.h5 and J_arc90.h5 (same recipe; the bounds file only changes the
# printed check), so the poster's R0 lineage is seed 3. Every start must be unlinked; its margins are logged (.json).
source "$(dirname "$0")/../common.sh"
source "$(dirname "$0")/common_jorge.sh"
k=0
for r in 3.4 3.5 3.6 3.7; do
  k=$((k + 1)); d=$ST/s$k
  mkdir -p "$d"; echo "$r" > "$d/r_over_a.txt"
  if [ "$r" = 3.6 ]; then
    [ -f "$d/planar.h5" ] || cp "$ST/J_planar_r3.6.h5" "$d/planar.h5"
    [ -f "$d/hinged.h5" ] || cp "$ST/J_arc90.h5" "$d/hinged.h5"
  fi
  C="--eq $EQ --vacuum --bounds $BND"
  make_start "$d/planar.h5" $C --nc 12 --r-over-a "$r" --rep planar --N 8 || continue
  make_start "$d/free.h5" $C --from-coils "$d/planar.h5" --rep xyz --N 8
  [ -f "$d/hinged.h5" ] || { make_start "$d/hinged_mixed.h5" $C --from-coils "$d/planar.h5" --rep arc --B 2 --M 5 \
    --chord-angle 90 && flatten "$d/hinged_mixed.h5" "$d/hinged.h5" "$EQ" && rm -f "$d/hinged_mixed.h5"; }
  manifest_add "$d"/r_over_a.txt "$d"/*.h5
done
