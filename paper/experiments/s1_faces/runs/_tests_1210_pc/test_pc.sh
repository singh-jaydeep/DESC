#!/bin/bash
# 2026-12-10 test (user): Jorge arc6/nocap/s0, 25 its each, same start and GPU (Modal, job s1_test_jorge_pc):
# reference = the sweep command (pc plasma grid 48,96, pc-k 40000) vs pc grid 24,48 + pc-k 5000.
# Purpose: seconds per iteration; all four arc6 seeds timed out at 2 h on stellar. Run from the repo root.
set -euo pipefail
export PYTHONPATH=$PWD XLA_FLAGS=--xla_gpu_autotune_level=0   # as common.sh
E=paper/experiments; I=$E/inputs; T=${RUNS_ROOT:-$E/s1_faces/runs}/_tests_1210_pc
COMMON=(--eq $I/equilibria/jorge_vac.h5 --vacuum --start $I/starts/faces_pert/JORGE_s0/arc6.h5
  --bounds $I/bounds/gil_jorge_L40.json --eval-mn 25,100 --field-n 50 --curv-grid linear --curv-n 300
  --cc-gap coils --cc-sel 2.5 --cc-k 30000 --pc-mode rows --pc-gap 0.003 --exp-pair-rows signed
  --link-mu 1e8 --current-band 0.5 --cc-neighbors 5 --maxiter 25)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[$(date +%T)] reference (sweep settings: pc 48,96 k 40000)"
python $E/s1_faces/code/stage2.py "${COMMON[@]}" --pc-plasma-mn 48,96 --pc-k 40000 --out $T/arc6_s0_ref25
echo "[$(date +%T)] test (pc 24,48 k 5000)"
python $E/s1_faces/code/stage2.py "${COMMON[@]}" --pc-plasma-mn 24,48 --pc-k 5000 --out $T/arc6_s0_pc24k5
echo "[$(date +%T)] done"
