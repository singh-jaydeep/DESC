# Handoff: s2_designs (QA designs B and F), 2026-11-30

**Mission.** Finish the rebuild of designs B and F through the paper pipeline (steps 4-6), report how close the
rebuilds come to the poster's designs, and deliver F60's final equilibrium, which unblocks s3. Spec:
`EXPERIMENTS.md` section 2 (it governs). Read the board's "For the agents" section first.

**Bounds rounded (2026-11-30)**: every bounds file now holds nice values (nearest 2 significant figures; `inputs/README.md`). `PROBLEMS.md` here was built from the unrounded values: **redo the dry builds and `problems.py` before confirming settings with the user.** Steps 1-3 ran at the unrounded `gil_qa_a0p12` values (kappa 16.667, d_cc 0.05976, d_pc 0.11952); the rounded ones (17, 0.06, 0.12; L 3.6 unchanged) are equal or looser on every bound, so steps 1-3 stand; step 4 onward uses the rounded file. The margins in the step-3 table are against the old values.

## State (details: LOG.md, newest at the bottom)

| step | B | F |
|---|---|---|
| 1 near axis (first order, cold) | done | done |
| 2 free boundary, basis 12 | done; gate passed narrowly | done; gate failed (iota crossed 2/5: islands; free boundary diverged after shell 4) |
| 3 single stage (Modal) | `3_single_stage/base` | `3_single_stage/from_k4` (started from shell 4, `FB_EQ=eq_fb_k4.h5`) |
| 3b field lines | nested past the edge; thin 2/9 chain at 0.065 m | 2/5 islands gone; nested past the edge |
| **accepted by the user** | yes (2026-11-30) | yes |

After step 3 (dense check, value/bound vs `gil_qa_a0p12.json`):

| | B base | F from_k4 |
|---|---|---|
| QS % (rho .25/.5/.75/1) | 0.47 / 0.46 / 0.72 / 1.35 | 0.66 / 0.63 / 1.04 / 1.96 |
| mean B.n (dense check) | 8.6e-4 | 1.55e-3 |
| coils | L 1.001, kappa 1.001, d_cc 1.018, d_pc 1.46 | L 1.002, kappa 1.001, d_cc 1.006, d_pc 1.43 |
| A; iota (traced) | 7.61; 0.244 -> 0.214 | 7.56; 0.381 -> 0.343 |

## Open items to watch and report

1. **B.n gap to the poster**: the poster's final designs have 7.8e-5 (B) and 5.8e-5 (F), 11x and 27x lower. Not like
   for like yet: no polish, and the paper bounds are tighter on L (8.7%) and d_cc (49%), both active (looser on kappa
   and d_pc). **Measure what step 4 recovers and report it to the user before step 5.**
2. B: thin 2/9 island chain at 0.065 m; traced edge iota 0.214 (floor 0.22).
3. F: traced edge iota 0.349 (floor 0.36); core QS 0.66% (0.26% before step 3).
4. The equilibrium's iota and the coils' traced iota differ by ~0.01-0.02: trust the traces.

## Next, in order

1. **Step 4, polish** (stage 2, every coil bound hard, best of 3 starts `jac`/`ones`/`pert`):
   ```
   DRY=1 bash paper/experiments/s2_designs/4_polish.sh B
   DRY=1 bash paper/experiments/s2_designs/4_polish.sh F from_k4
   python paper/experiments/tools/problems.py paper/experiments/s2_designs     # read PROBLEMS.md; confirm with the user
   bash paper/experiments/s2_designs/4_polish.sh B
   bash paper/experiments/s2_designs/4_polish.sh F from_k4                      # writes runs/F60/4_polish/
   ```
   Six stage-2 runs (maxiter 800 each). Dry builds and PROBLEMS.md redone 2026-12-08 (rounded bounds; F `--cc-k
   200000`; no current band in the polish, user). On Modal: `modal run --detach paper/experiments/cloud/app.py --jobs
   s2_polish`, then `python paper/experiments/cloud/harvest.py s2_designs`. Pick the best start per design by B.n among feasible, unlinked, tidy
   results (render them: `render.sh` has a `step3` mode; add the polished coils the same way); note the choice in LOG.
2. **Report to the user**: B.n after polish vs the poster; the renders.
3. **Step 5, final free boundary at basis 14** (1.4-2.4 h each on the laptop):
   `bash 5_fb14.sh B <best>` and `bash 5_fb14.sh F60 <best> from_k4` (the third argument is F's step-3 variant).
4. **Field lines of the final coils** (as `3b_trace.sh`, on `runs/<RUNG>/4_polish/<best>/result.h5` with
   `runs/<RUNG>/5_fb14/eq_fb.h5`); then **step 6**, `bash 6_metrics.sh B <best>` and `bash 6_metrics.sh F60 <best>`.
5. Tell the s3 agent (board row) when `runs/F60/5_fb14/eq_fb.h5` exists.
6. Optional (2.2.2, ask the user): F's tighter fold rungs F45, F30 (`FOLD=45 FROM=... EQ=... bash 4_polish.sh F`).

## Deliverables

`findings.md`: one table per design (B.n mean/max, QS at 4 radii, iota and its traced profile, A, coil margins,
nested to where), the poster's numbers beside them, the renders looked at, and the trade-offs taken.

## Pitfalls seen here

- The free boundary creases the boundary angle at higher shells; `bdry_repair` fixes the angle, not a missing flux
  surface. If a free boundary diverges, trace the coils first (2b): the cause was islands, not the solver.
- `run_na2.py` measures coil bounds at polyline nodes; dense checks can be worse (F's d_cc was 0.80). Step 3 fixes it.
- A local GPU job can die with `CUDA_ERROR_ILLEGAL_ADDRESS` (intermittent): rerun; finished shells and steps are kept.
- `harvest.py` replaces local files that differ and keeps them as `.local`: check which version you want.
