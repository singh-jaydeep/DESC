#!/bin/bash
# Section 1: the new planar1 + modular starts of the faces sweep (EXPERIMENTS.md 1.3), into inputs/starts/faces/.
#
#   bash paper/experiments/s1_faces/build_starts.sh            (CPU, one at a time, ~minutes each)
#   ONLY="QA:8:3.35" bash ...                                   one seed (CFG:SEED:R_OVER_A)
#
# Same recipe as the existing seeds (inputs/starts/faces/build_starts.sh, the poster's): circles centred on the
# axis, 4 per half period, radius r/a x a, raised to FourierPlanarCoil N 8 (planar1); modular = FourierXYZCoil N 8
# converted from those circles. Built with the poster's make_start.py, checked by this sweep's score.py against
# faces_precise_<CFG>.json (dense check, must be unlinked; feasibility is reported, not required), added to
# inputs/MANIFEST.sha256.
#   QA_s8   r/a 3.35  (replaces s1, s2, infeasible under the QA set; decided 2026-11-19)
#   QH_s10..s14  r/a 2.3, 2.35, 2.45, 2.55, 2.7  (QH has no feasible circle start at 4 coils/hp; unlinked required)
# Output per seed: inputs/starts/faces/<CFG>_s<k>/{r_over_a.txt, planar1.h5, modular.h5, *.json, *.log,
#   score_planar1.json, score_modular.json}
source "$(dirname "$0")/../common.sh"
build() {  # build CFG SEED R_OVER_A
  local cfg=$1 s=$2 r=$3 d=$IN/starts/faces/$1_s$2
  local B=$IN/bounds/faces_precise_$cfg.json
  mkdir -p "$d"; echo "$r" > "$d/r_over_a.txt"
  make_start "$d/planar1.h5" --eq precise_$cfg --nc 4 --r-over-a "$r" --rep planar --N 8 --vacuum --bounds "$B" || return 1
  make_start "$d/modular.h5" --eq precise_$cfg --vacuum --bounds "$B" --from-coils "$d/planar1.h5" --rep xyz --N 8 || return 1
  for cls in planar1 modular; do
    (cd "$REPO" && $PY "$EXP/score.py" "$d/$cls.h5" precise_$cfg "$B" "$d/score_$cls.json" 2>/dev/null | tail -1)
  done
  manifest_add "$d/r_over_a.txt" "$d/planar1.h5" "$d/modular.h5"
}
for x in ${ONLY:-QA:8:3.35 QH:10:2.3 QH:11:2.35 QH:12:2.45 QH:13:2.55 QH:14:2.7}; do
  IFS=: read -r cfg s r <<< "$x"; build "$cfg" "$s" "$r"
done
