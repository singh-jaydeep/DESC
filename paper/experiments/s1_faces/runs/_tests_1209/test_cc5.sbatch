#!/bin/bash
# 2026-12-09 test (user): Jorge arc4/nocap/s0 with --cc-k 30000 --cc-neighbors 5 --eval-mn 25,100 (full run),
# after a 25-iteration reference on the sweep's settings (seconds per iteration on the B200).
#SBATCH -J jorge-cc5-test
#SBATCH -p gpu
#SBATCH -q gpu-short
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o cluster_logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
ENV=/scratch/gpfs/EKOLEMEN/jaydeeps/envs/desc-paper-cu13
export PATH=$ENV/bin:$PATH NO_CAP=1 PYTHONPATH=$PWD XLA_FLAGS=--xla_gpu_autotune_level=0   # as common.sh
E=paper/experiments; I=$E/inputs; T=$E/s1_faces/runs/_tests_1209
echo "commit $(git rev-parse --short HEAD) on $(hostname) gpu $CUDA_VISIBLE_DEVICES"
COMMON=(--eq $I/equilibria/jorge_vac.h5 --vacuum --start $I/starts/faces_pert/JORGE_s0/arc4.h5
  --bounds $I/bounds/gil_jorge_L40.json --field-n 50 --curv-grid linear --curv-n 300 --cc-gap coils --cc-sel 2.5
  --pc-mode rows --pc-plasma-mn 48,96 --pc-gap 0.003 --pc-k 40000 --exp-pair-rows signed --link-mu 1e8
  --current-band 0.5)
echo "[$(date +%T)] reference (sweep settings, 25 its)"
python $E/tools/stage2.py "${COMMON[@]}" --eval-mn 25,25 --cc-k 80000 --maxiter 25 --out $T/arc4_s0_ref25
echo "[$(date +%T)] new (cc-k 30000, 5 neighbours, eval 25,100, 800 its)"
python $E/tools/stage2.py "${COMMON[@]}" --eval-mn 25,100 --cc-k 30000 --cc-neighbors 5 --maxiter 800 --out $T/arc4_s0_cc5_e100
echo "[$(date +%T)] done"
