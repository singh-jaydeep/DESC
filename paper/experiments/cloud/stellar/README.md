# stellar-AI cluster (Princeton)

The same drivers as on the laptop and Modal, on B200 GPUs. Decided 2026-11-30 (user): cluster first, Modal if the
queue is too long; at most 4 GPUs at a time for s1 QA (the account, `kolemen`, is far over its fair share; usage
decays with a 15-day half-life).

- Checkout: `/scratch/gpfs/EKOLEMEN/jaydeeps/DESC2-paper` (https clone of this branch). The `.h5` inputs are not in
  git: rsync `paper/experiments/inputs/` from the laptop and check `sha256sum -c MANIFEST.sha256` there.
- Environment: `/scratch/gpfs/EKOLEMEN/jaydeeps/envs/desc-paper-cu13` (conda python 3.12 +
  `pip install -r requirements-cu13.txt`). Not the cuda12 pins of `cloud/requirements.txt`: on B200s their cuBLAS
  12.9 warns of silent data corruption.
- Limits (QOS, per user): gpu-short (<= 4 h) and gpu-medium (<= 1 day) 10 running / 10 submitted; gpu-test 30 min.
  GPU billing 256 per GPU.
- Run (chains, since 2026-11-30): from the checkout, `python paper/experiments/cloud/stellar/make_list.py s1_QA cluster_lists/s1_QA.txt`, then
  `bash paper/experiments/cloud/stellar/start_chains.sh cluster_lists/s1_QA.txt 4` (4 chains of 45 min gpu-short jobs =
  at most 4 GPUs; `run_chain.sbatch`). `run_lane.sbatch` (one 8 h gpu-medium job per GPU) waited on a full partition.
  Logs `cluster_logs/`. Records land in the experiment's `runs/` and LOG.md; bring them back with rsync of
  `runs/` (text records are committed from the laptop).
- Measured 2026-11-30: single-GPU jobs started within 30 s; QA arc4 6.6 min per run; QH arc8 24-31 min
  (728-944 inner iterations). Reproducible step for step on B200 (same iterates in two runs).
