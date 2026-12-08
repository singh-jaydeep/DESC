#!/bin/bash
# s2: 3D renders to judge the coils by eye (EXPERIMENTS.md section 0: look at every coilset before calling it better).
#
#   bash paper/experiments/s2_designs/render.sh step3     B base and F from_k4 after the single stage, each with the
#                                                         poster's design on its own equilibrium for comparison
#   bash paper/experiments/s2_designs/render.sh step4     B and F60 after the polish: the three starts (jac, ones,
#                                                         pert) and the step-3 coils, on the step-3 equilibrium
#
# Writes    runs/renders/<D>_<what>.html, <D>_poster.html (open in a browser; local only, not in git)
source "$(dirname "$0")/../common.sh"
WHAT=${1:?step3}
mkdir -p "$RUNS/renders"
case $WHAT in
  step3)
    for D in B F; do
      V=$([ $D = B ] && echo base || echo from_k4)
      SS=$RESULTS/$D/3_single_stage/$V
      # the rebuild: step-3 coils on their own equilibrium, against the paper bounds
      render "$RUNS/renders/${D}_step3.html" --eq "$SS/eq_k6.h5" --bounds "$INPUTS/bounds/gil_qa_a0p12.json" \
        --vacuum --title "Design $D, step 3 ($V), bounds gil_qa_a0p12" --h5 "${D}_step3=$SS/coils_k6.h5"
      # the poster's design, on its equilibrium, against its own bounds
      P=$INPUTS/references/design$D
      render "$RUNS/renders/${D}_poster.html" --eq "$P/eq.h5" --bounds "$P/bounds.json" --vacuum \
        --title "Design $D, poster (bounds fa_qa2_a0167)" --h5 "${D}_poster=$P/coils.h5"
    done ;;
  step4)
    for D in B F; do
      V=$([ $D = B ] && echo base || echo from_k4); R=$([ $D = B ] && echo B || echo F60)
      SS=$RESULTS/$D/3_single_stage/$V; P4=$RESULTS/$R/4_polish
      render "$RUNS/renders/${R}_step4.html" --eq "$SS/eq_k6.h5" --bounds "$INPUTS/bounds/gil_qa_a0p12.json" \
        --vacuum --title "Design $R, step 4 polish (3 starts) vs step 3, bounds gil_qa_a0p12" \
        --h5 "step3=$SS/coils_k6.h5" --h5 "jac=$P4/jac/result.h5" --h5 "ones=$P4/ones/result.h5" \
        --h5 "pert=$P4/pert/result.h5"
    done ;;
  *) echo "what: step3 | step4"; exit 1 ;;
esac
