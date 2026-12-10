#!/bin/bash
# 2026-12-10 test (user): Jorge arc6/nocap/s0, 25 its each, same start and GPU:
# reference = the sweep command (pc plasma grid 48,96, pc-k 40000) vs pc grid 24,48 + pc-k 5000.
# Purpose: seconds per iteration; arc6 s0/s1 timed out at 2 h (outer 3 ran ~95 min).
#SBATCH -J jorge-pc-test
#SBATCH -p gpu
#SBATCH -q gpu-short
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o cluster_logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
ENV=/scratch/gpfs/EKOLEMEN/jaydeeps/envs/desc-paper-cu13
export PATH=$ENV/bin:$PATH NO_CAP=1 PYTHONPATH=$PWD XLA_FLAGS=--xla_gpu_autotune_level=0   # as common.sh
E=paper/experiments; I=$E/inputs; T=$E/s1_faces/runs/_tests_1210_pc
echo "commit $(git rev-parse --short HEAD) on $(hostname) gpu $CUDA_VISIBLE_DEVICES"
COMMON=(--eq $I/equilibria/jorge_vac.h5 --vacuum --start $I/starts/faces_pert/JORGE_s0/arc6.h5
  --bounds $I/bounds/gil_jorge_L40.json --eval-mn 25,100 --field-n 50 --curv-grid linear --curv-n 300
  --cc-gap coils --cc-sel 2.5 --cc-k 30000 --pc-mode rows --pc-gap 0.003 --exp-pair-rows signed
  --link-mu 1e8 --current-band 0.5 --cc-neighbors 5 --maxiter 25)
echo "[$(date +%T)] reference (sweep settings: pc 48,96 k 40000)"
python $E/s1_faces/code/stage2.py "${COMMON[@]}" --pc-plasma-mn 48,96 --pc-k 40000 --out $T/arc6_s0_ref25
echo "[$(date +%T)] test (pc 24,48 k 5000)"
python $E/s1_faces/code/stage2.py "${COMMON[@]}" --pc-plasma-mn 24,48 --pc-k 5000 --out $T/arc6_s0_pc24k5
echo "[$(date +%T)] done"
