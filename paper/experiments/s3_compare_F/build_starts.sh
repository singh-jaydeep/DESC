#!/bin/bash
# Section 3: cold starts of every arm on the REBUILT design F (fold-60 rung), 4 seeds (EXPERIMENTS.md 3.2).
#
#   bash paper/experiments/s3_compare_F/build_starts.sh        (after s2's F60 step 5; CPU, one at a time)
#
# Equilibrium: ../s2_designs/runs/F60/5_fb14/eq_fb.h5. Per seed k = 1..4 at r/a 3.2, 3.3, 3.4, 3.5 (5 coils per half
# period, poster make_start.py, bounds gil_qa_a0p12.json):
#   planar.h5   circles -> FourierPlanarCoil N 8                     (--rep planar --N 8)
#   free.h5     FourierXYZCoil N 8 fitted to the same circles         (--from-coils planar.h5 --rep xyz --N 8)
#   hinged.h5   two-face arcs fitted to the same circles, hinges inboard-outboard (--rep arc --B 2 --M 5
#               --chord-angle 90), flattened. stage2.py --fix-hinge-z 0 snaps them to z = 0 itself and prints the
#               largest move and the START verdict: check it with a dry look before the arm runs. If the snap breaks
#               feasibility, the fallback is a z = 0 lens start per seed (make_z0_start.py, not yet runnable: to-do).
# Output: inputs/starts/compare_F_rebuilt/s<k>/{r_over_a.txt, planar.h5, free.h5, hinged.h5, *.json, *.log},
#   added to inputs/MANIFEST.sha256 (the equilibrium's sha256 in eq.sha256, so a rebuilt F invalidates them visibly).
source "$(dirname "$0")/../common.sh"
EQ=$EXP/../s2_designs/runs/F60/5_fb14/eq_fb.h5
[ -f "$EQ" ] || { echo "F60's final equilibrium is missing ($EQ): run s2 first"; exit 1; }
B=$IN/bounds/gil_qa_a0p12.json
k=0
for r in 3.2 3.3 3.4 3.5; do
  k=$((k + 1)); d=$IN/starts/compare_F_rebuilt/s$k
  mkdir -p "$d"; echo "$r" > "$d/r_over_a.txt"; sha256sum "$EQ" > "$d/eq.sha256"
  C="--eq $EQ --vacuum --bounds $B"
  make_start "$d/planar.h5" $C --nc 5 --r-over-a "$r" --rep planar --N 8 || continue
  make_start "$d/free.h5" $C --from-coils "$d/planar.h5" --rep xyz --N 8
  make_start "$d/hinged_mixed.h5" $C --from-coils "$d/planar.h5" --rep arc --B 2 --M 5 --chord-angle 90 &&
    flatten "$d/hinged_mixed.h5" "$d/hinged.h5" "$EQ" && rm -f "$d/hinged_mixed.h5"
  manifest_add "$d"/r_over_a.txt "$d"/eq.sha256 "$d"/*.h5
done
