#!/bin/bash
# s1: the faces-sweep starts, one folder per seed; every class of a seed is fitted from the same coils
# (EXPERIMENTS.md 1.3; seeds = perturbed shapes, decided 2026-11-19).
#
#   bash paper/experiments/s1_faces/build_starts.sh [QA] [QH] [JORGE]    (CPU, one start at a time; DONE: built)
#   JORGE (added 2026-12-08): the Jorge 2022 QI; its planar1 / modular are s4's checked starts
#   (inputs/starts/jorge/s<k+1>/{planar,free}.h5: seed 0 = the poster's r/a 3.6 circles, 12 per half period,
#   seeds 1-3 = the same 0.5 a perturbations); arcs fitted here like QA/QH (free hinges, phase rule)
#
# Writes    inputs/starts/faces_pert/<CFG>_s<k>/   planar1, modular, arc2..arc8 (.h5), seed.json, score_<class>.json
#           (registered in inputs/MANIFEST.sha256). Figures: starts_figs/ (README).
source "$(dirname "$0")/../common.sh"

# ---- settings ----
AMP_REL=${AMP_REL:-0.5}                              # perturbation: largest displacement, in units of the plasma's a
declare -A A=([QA]=0.171778 [QH]=0.124334 [JORGE]=0.12498)         # minor radius a of precise_QA / precise_QH (m)
declare -A R_OVER_A=([QA]=3.2 [QH]=2.5 [JORGE]=3.6)            # the base circles' radius (already built, faces/<CFG>_s0)
declare -A NSEEDS=([QA]=4 [QH]=8 [JORGE]=4)
PHASES=(0 0.25 0.5 0.75 0.125 0.375 0.625 0.875)     # seed k's hinge rotation, as a fraction of one face
ALL_CLASSES="planar1 modular arc2 arc3 arc4 arc5 arc6 arc7 arc8"

for CFG in ${*:-QA QH}; do
  EQ=precise_$CFG
  BOUNDS=$INPUTS/bounds/faces_precise_$CFG.json
  BASE=$INPUTS/starts/faces/${CFG}_s0                # 4 circles per half period, FourierPlanarCoil N 8
  CLASSES=$ALL_CLASSES; ARCS="2 3 4 5 6 7 8"
  if [ "$CFG" = JORGE ]; then
    EQ=$INPUTS/equilibria/jorge_vac.h5; BOUNDS=$INPUTS/bounds/gil_jorge_L40.json
    CLASSES="planar1 modular arc2 arc3 arc4 arc6"; ARCS="2 3 4 6"   # the cut-down matrix (EXPERIMENTS.md 4)
  fi
  for ((k = 0; k < NSEEDS[$CFG]; k++)); do
    D=$INPUTS/starts/faces_pert/${CFG}_s$k
    PHASE=${PHASES[$k]}
    AMP=$($PY -c "print($AMP_REL * ${A[$CFG]} if $k else 0.0)")
    mkdir -p "$D"
    printf '{"r_over_a": %s, "amp_rel": %s, "amp_m": %s, "perturb_seed": %s, "hinge_phase": %s}\n' \
      "${R_OVER_A[$CFG]}" "$([ $k = 0 ] && echo 0 || echo $AMP_REL)" "$AMP" "$k" "$PHASE" > "$D/seed.json"

    # 1. planar1: seed 0 = the base circles (every class of seed 0 exists already: copied);
    #    seed k >= 1 = the base circles with an in-plane low-mode shape change (|n| <= 3), largest displacement AMP
    if [ "$CFG" = JORGE ]; then
      [ -f "$D/planar1.h5" ] || cp "$INPUTS/starts/jorge/s$((k + 1))/planar.h5" "$D/planar1.h5"
      [ -f "$D/modular.h5" ] || cp "$INPUTS/starts/jorge/s$((k + 1))/free.h5" "$D/modular.h5"
      printf '{"r_over_a": 3.6, "amp_rel": %s, "perturb_seed": %s, "hinge_phase": %s, "from": "starts/jorge/s%s"}\n' \
        "$([ $k = 0 ] && echo 0 || echo $AMP_REL)" "$((k + 1))" "$PHASE" "$((k + 1))" > "$D/seed.json"
    elif [ ! -f "$D/planar1.h5" ]; then
      if [ $k = 0 ]; then
        for c in $CLASSES; do cp "$BASE/$c.h5" "$D/$c.h5"; done
      else
        perturb_planar "$BASE/planar1.h5" "$D/planar1.h5" $k "$AMP"
      fi
    fi

    # 2. modular: FourierXYZCoil N 8 fitted to planar1
    FIT="--eq $EQ --vacuum --bounds $BOUNDS --from-coils $D/planar1.h5"
    make_start "$D/modular.h5" $FIT --rep xyz --N 8

    # 3. arc<B>: B planar faces fitted to planar1 (chord fit, M 5), hinges at equal intervals from the seed's phase,
    #    flattened to one CoilSet
    for B in $ARCS; do
      [ -f "$D/arc$B.h5" ] && continue
      make_start "$D/arc${B}_mixed.h5" $FIT --rep arc --B $B --M 5 --hinges phase --phase "$($PY -c "print($PHASE / $B)")" &&
        flatten "$D/arc${B}_mixed.h5" "$D/arc$B.h5" "$EQ" && rm -f "$D/arc${B}_mixed.h5" &&
        mv "$D/arc${B}_mixed.json" "$D/arc$B.json" && mv "$D/arc${B}_mixed.log" "$D/arc$B.log"
    done

    # 4. every start's dense check against the bounds (starts need only be unlinked; the AL starts infeasible)
    for c in $CLASSES; do
      [ -f "$D/score_$c.json" ] || score_start "$D/$c.h5" "$EQ" "$BOUNDS" "$D/score_$c.json"
    done
    manifest_add "$D"/seed.json "$D"/*.h5
  done
done
