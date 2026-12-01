# s1_faces launch log

Rows are appended by `common.sh`; notes in between by hand.

| start | end | step | exit |
|---|---|---|---|

**2026-11-19, new starts** (`build_starts.sh`, poster make_start.py, dense check by `score.py`; margins value/bound):

| seed | r/a | L | kappa | d_cc | d_pc | linked | verdict |
|---|---|---|---|---|---|---|---|
| QA_s8 | 3.35 | 0.702 | 0.149 | 1.049 | 1.196 | 0 | feasible |
| QH_s10 | 2.3 | 0.614 | 0.256 | 1.042 | 0.633 | 0 | fails d_pc |
| QH_s11 | 2.35 | 0.628 | 0.250 | 0.958 | 0.690 | 0 | fails d_cc, d_pc |
| QH_s12 | 2.45 | 0.654 | 0.240 | 0.789 | 0.803 | 0 | fails d_cc, d_pc |
| QH_s13 | 2.55 | 0.681 | 0.231 | 0.620 | 0.916 | 0 | fails d_cc, d_pc |
| QH_s14 | 2.7 | 0.721 | 0.218 | 0.367 | 1.086 | 0 | fails d_cc |

planar1 and modular agree to every digit (modular is fitted to the same circles). All unlinked, as 1.3 requires; the
QH starts are infeasible as expected (no feasible circle start at 4 coils/hp on QH: d_cc and d_pc trade against each
other as r/a moves). Added to inputs/MANIFEST.sha256.

**2026-11-19/20, perturbed seeds built** (`build_starts.sh`, `inputs/starts/faces_pert/`, AMP_REL 0.5; figures
`starts_figs/QA_seeds.png`, `QH_seeds.png`). 108 starts (QA 4 seeds, QH 8 seeds, 9 classes), **none linked**.
Ranges (value / bound): L 0.67-0.72; kappa 0.16-2.88 (the arc2 fits wiggle: two M 5 faces on a smooth loop, 0.79
already on the unperturbed QA circle); d_cc 0.56-1.98; d_pc 0.37-1.06. QA: d_pc 0.86-1.05 (arc2 lowest). QH: every
start inside d_pc, as the unperturbed circles already are (s0 d_pc 0.86, d_cc 0.70); deepest s7 (d_pc 0.37) and s4
(0.51). The AL starts from infeasible points; watch QH s4/s7 in the first runs.
Dry builds (`DRY=1 CAPS="nocap 30" run_sweep.sh QA`): 64 / 64 clean -> `PROBLEMS.md`.
| 2026-11-30 21:59:40 | 22:08:44 | QA/arc4/nocap/s0 | 0 (cloud) |

**2026-11-30 evening, the stellar-AI cluster** (B200; `cloud/stellar/README.md`).
- cuda12 pins warn on B200 (cuBLAS 12.9: silent data corruption with concurrent kernels); user chose a cuda13 env
  (`cloud/stellar/requirements-cu13.txt`, cuBLAS 13.10; every other pin unchanged). Clean on a 1-GPU test.
- Reproduction `QA/arc4/nocap/s0` on the cluster (rounded bounds; the Modal smoke test, unrounded, kept on the cluster
  as `s0_modal`): gtol, 4 outer / 425 inner, 6.6 min; bn 3.52e-4 (Modal 3.79e-4: L, the only active bound, rose
  5.153 -> 5.2 m); kappa/dcc/dpc 0.65/1.36/1.64, folds within ~2 deg. Accepted as the sweep's run.
- Fair share (user asked): account `kolemen` at 66% of the cluster vs a 25% share, decay half-life 15 days; QOS
  gpu-short/gpu-medium 10 running / 10 submitted per user. **User: 4 GPUs at a time for QA; QH decided after.**
  Lanes (`cloud/stellar/run_lane.sbatch`, 4 array tasks, each runs its share in turn) instead of a 120-task array.
- QH arc8 nocap s0 and s7 at maxiter 1600 (tests, moved aside to `runs/_tests_maxiter1600/` on the cluster; the
  sweep reruns them at 800): both gtol, 728 / 944 inner, 24 / 31 min, bn 7.69e-4 / 7.72e-4 (RR-02 arc8 7.06-7.71e-4,
  other bounds); active L, kappa (+ dpc on s7). One long subproblem (outer 5: 548 / 712 inner) carries the B.n
  (8.4e-4 -> 7.7e-4); the tail to KKT is 27-32 inner with B.n unchanged in the 4th digit. Dense kappa 1.0027 /
  1.0037 of the bound: within the 1% rule, above the 0.12% the N = 300 grid was expected to miss (8 faces, ~37
  nodes per face): track per class.
- **Decisions (user)**: QH maxiter 1600 -> 800, unconverged runs accepted and reported (EXPERIMENTS.md 1.4, 1.7);
  link stop in stage2.py (every 25 inner steps; section 0). Link-stop test (QA arc4 s0, check every step, 40 its):
  iterates identical to the reproduction's (so the check does not perturb the solve, and the B200 runs are
  deterministic); overhead < 1% at every 25. Note: a run cut by maxiter inside a subproblem can end with the
  "stalled at a feasible point" message: classify unconverged runs by nit == maxiter, not by message.
