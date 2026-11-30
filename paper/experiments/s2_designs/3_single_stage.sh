#!/bin/bash
# s2 step 3: single stage, the equilibrium and the coils optimized together (EXPERIMENTS.md 2.1 step 3, 2.3).
#
#   bash paper/experiments/s2_designs/3_single_stage.sh B|F [VARIANT] [extra single_stage.py flags]
#   FB_EQ=eq_fb_k4.h5 bash ... F from_k4      VARIANT: start from an earlier free-boundary shell (F, gate 2026-11-30)
#
# VARIANT (default base) names the output folder, so trade-off variants (2.2.7: other --tau-qs-rel, --tau-bn,
# --qs-rho, A window) sit side by side; extra flags come last, so they override the settings below.
#
# Reads     runs/<D>/2_fb12/{eq_fb.h5, coils_flat.h5}
# Writes    runs/<D>/3_single_stage/<VARIANT>/   eq_k1..6.h5, coils_k1..6.h5, result.json, run.log
# Runs on   Modal A100, ~1 h (cloud jobs s2_ss_B, s2_ss_F, s2_ss_F_k4)
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}; VARIANT=${2:-base}; shift; [ $# -gt 0 ] && shift

# ---- settings ----
case $D in
  B) PER_DESIGN=(--iota-min 0.22) ;;                  # iota floor everywhere
  F) PER_DESIGN=(--iota-min 0.36 --fold-max 60) ;;    # + fold <= 60 deg (fold sides from the start)
  *) echo "design B or F"; exit 1 ;;
esac
FB=$RESULTS/$D/2_fb12
OUT=$RUNS/$D/3_single_stage/$VARIANT

ARGS=(
  --eq "$FB/${FB_EQ:-eq_fb.h5}" --start "$FB/coils_flat.h5" --out "$OUT"
  # continuation: boundary modes |m|,|n| <= k free, k = 1..6, 50 iterations each; the boundary angle repaired
  # before every k. Solver proximal-lsq-composite on [equilibrium, coils]; ForceBalance, fixed Psi, p = 0,
  # current = 0, R_00 and the sum of coil currents fixed
  --kmin 1 --kmax 6 --maxiter 50 --repair-steps
  # weighted terms (weight 1 / (tau x scale)): B.n (tau 5e-4; GL 64 per arc, LinearGrid(25,25)); QS (1,0) at four
  # radii (tau 0.15 x the start's rms); aspect ratio window; volume +-2% (built in)
  --tau-bn 5e-4 --qs-rho 0.25,0.5,0.75,1.0 --tau-qs-rel 0.15 --A-min 6.6 --A-max 7.6
  "${PER_DESIGN[@]}"
  # coil bounds (Gil's QA set at a = 0.12 m): L and kappa on LinearGrid(N=300); d_cc and d_pc as smooth top-k rows
  # (40000 / 32000, selected within 1.6 x bound); plasma rows on LinearGrid(40,40) following the boundary, with
  # 2 mm allowed for the gap between rows (decided 2026-11-19)
  --bounds "$INPUTS/bounds/gil_qa_a0p12.json"
  --coil-grid-n 300 --cc-rows 40000 --pc-rows 32000 --rows-select 1.6 --plasma-mn 40,40 --pc-gap 0.002
  # coil class: every hinge exactly on z = 0; each current within 1 -+ 0.5 of the mean
  --fix-hinge-z 0 --current-band 0.5
)
run_step "$OUT" $PY "$CODE/single_stage.py" "${ARGS[@]}" "$@" $([ "${DRY:-0}" = 1 ] && echo --dry)
