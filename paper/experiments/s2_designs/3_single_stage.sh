#!/bin/bash
# Section 2, step 3: single stage (equilibrium + coils), basis 12, k = 1..6 (EXPERIMENTS.md 2.1 step 3, settings 2.3).
#
#   bash paper/experiments/s2_designs/3_single_stage.sh B|F [VARIANT] [extra single_stage.py flags]
#
# VARIANT (default "base") names the output folder runs/<D>/3_single_stage/<VARIANT>/, so QS-vs-B.n trade-off
# variants (2.2.7: smaller --tau-qs-rel, larger --tau-bn, --qs-rho, the A window) sit next to the baseline, each
# with its own launch.txt. Extra flags are appended, so they override the baseline below.
#
# single_stage.py: proximal-lsq-composite on [eq, coils]; ForceBalance, fixed Psi, p = 0, current = 0, boundary
#   modes outside |m|,|n| <= k and R_00 fixed, sum of currents fixed, every hinge at z = 0 (exact); per k maxiter 50,
#   secant, inner solve tol 1e-6; boundary repair before every k. Weighted terms (weight 1 / (tau x scale)):
#   B.n tau 5e-4 (GL 64 per arc, LinearGrid(25,25)); QS (1,0) at rho .25/.5/.75/1, tau 0.15 x the start's rms;
#   A in [6.6, 7.6]; iota >= floor (B 0.22, F 0.36); volume +-2%; coil bounds gil_qa_a0p12.json (L, kappa on
#   LinearGrid(N=300), d_cc and d_pc smooth top-k rows 40000 / 32000, select 1.6 x bound, plasma rows on
#   LinearGrid(40,40) following the boundary with --pc-gap 0.002 m (decided 2026-11-19: the computed worst-case gap
#   is 94% of d_pc on F; measured node-minimum error <= 0.25 mm; LOG.md); current band +-0.5; F also fold <= 60 deg
#   (sides from the start).
# Input:  runs/<D>/2_fb12/{eq_fb.h5, coils_flat.h5}; FB_EQ=eq_fb_k4.h5 takes shell 4's equilibrium instead (F: the
#   free boundary diverged after shell 4, gate 2026-11-30 in LOG.md; run as variant from_k4)
# Output: runs/<D>/3_single_stage/<VARIANT>/{eq_k1..6.h5, coils_k1..6.h5, anchors.json, result.json, run.log}
# Compute: needed an A100 40 GB (~1 h) on the poster; NOT YET DECIDED where (Modal or a cluster): see README.
source "$(dirname "$0")/../common.sh"
D=${1:?design B or F}; V=${2:-base}; shift; [ $# -gt 0 ] && shift
case $D in
  B) X="--iota-min 0.22" ;;
  F) X="--iota-min 0.36 --fold-max 60" ;;
  *) echo "design B or F"; exit 1 ;;
esac
IN2=${FROM_FB:-$RUNS/$D/2_fb12}   # FROM_FB=dir: another eq_fb.h5 + coils_flat.h5 (e.g. a prototype with DRY=1)
EQF=${FB_EQ:-eq_fb.h5}            # FB_EQ=eq_fb_k4.h5: start from an earlier free-boundary shell (F, 2026-11-30)
OUT=$RUNS/$D/3_single_stage/$V
run_step "$OUT" $PY paper/single_stage.py --eq "$IN2/$EQF" --start "$IN2/coils_flat.h5" \
  --bounds "$IN/bounds/gil_qa_a0p12.json" --out "$OUT" \
  --fix-hinge-z 0 --current-band 0.5 --A-min 6.6 --A-max 7.6 $X \
  --qs-rho 0.25,0.5,0.75,1.0 --tau-bn 5e-4 --tau-qs-rel 0.15 \
  --coil-grid-n 300 --cc-rows 40000 --pc-rows 32000 --rows-select 1.6 --plasma-mn 40,40 --pc-gap 0.002 \
  --kmin 1 --kmax 6 --maxiter 50 --repair-steps "$@" $([ "${DRY:-0}" = 1 ] && echo --dry)
