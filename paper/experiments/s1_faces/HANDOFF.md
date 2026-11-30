# Handoff: s1_faces (field error vs number of planar faces per coil), 2026-11-30

**Mission.** On precise_QA and precise_QH (fixed boundary, vacuum, 4 coils per half period), run the faces sweep:
planar (1 face), two-face to eight-face arcs (arc2..arc8) at turning-angle caps {none, 90, 60, 30} deg, and smooth
modular coils, from the same seeds for every class; the result is field error (B.n) vs number of faces, with the
spread over seeds. Spec: `EXPERIMENTS.md` section 1. Read the board's "For the agents" section first.

**Bounds rounded (2026-11-30)**: every bounds file now holds nice values (nearest 2 significant figures; `inputs/README.md`). `PROBLEMS.md` here was built from the unrounded values: **redo the dry builds and `problems.py` before confirming settings with the user.** The smoke test below ran at the unrounded QA bounds (now L 5.2, kappa 12 looser; d_cc 0.085, d_pc 0.17 tighter by 0.6%); its result was far from d_cc/d_pc, so it still stands as a timing and plumbing check.

## State

- Seeds built and plotted (`starts_figs/`): QA 4 seeds, QH 8 seeds, every class fitted from each seed's planar
  circles (`build_starts.sh`); all unlinked. Watch: QH seeds 4 and 7 start deep inside the plasma clearance (d_pc
  0.51 / 0.37 of the bound); arc2 fits wiggle (kappa up to 2.88 of the bound). The AL starts from infeasible points;
  record it per run.
- All dry builds clean: QA 64, QH 128 (`PROBLEMS.md`).
- Cloud jobs ready: `s1_QA` (120 runs), `s1_QH` (240), `s1_<CFG>_<class>` (one class), `s1_smoke` (one run).
- **Smoke test 2026-11-30**: see the end of this file.

## Compute: the main concern

360 runs, ~70 A100-hours at RR-02's rate (~12 min per run; QH runs have maxiter 1600 and take longer). Wall time is
what matters: the user wants the sweep done soon. Plan (user, 2026-11-30): **the stellar-AI cluster first** (one
array task per run, `cloud/jobs.py` names; the board's "For the agents" section), **Modal if the queue is too long**
(`modal run --detach paper/experiments/cloud/app.py --jobs s1_QA`, then `s1_QH`; containers run in parallel, so the
wall time is about one run's). Measure the queue and the per-run time on the cluster first, with a few runs, and tell
the user the expected wall time before launching everything.

## Next, in order

1. Read the smoke-test result below; if the cluster is used, reproduce one run there first (`s1_QA_arc4_nocap_s0`)
   and compare its `score.json` with the Modal one.
2. Confirm the settings with the user (`PROBLEMS.md`, `run_sweep.sh`'s argument list).
3. `s1_QA` (120), check a handful of results (render; `table.py`), then `s1_QH` (240).
4. Harvest (`cloud/harvest.py s1_faces`, or bring the cluster's `runs/` back), `python table.py` -> `runs/faces.csv`.
5. Report: B.n vs faces per cap, spread over seeds, feasibility and linking per run, the modular floor.

## Deliverables

`findings.md`: the table (per class and cap: best, median, spread over seeds), notes for the figure (layout deferred
to the user), and anything that ended linked or infeasible.

## Smoke test (Modal, 2026-11-30, after the self-contained refactor)

**Passed.** `s1_smoke` (= `s1_QA_arc4_nocap_s0`) on an A100-40GB from commit 88c701467: the image ships only
`paper/experiments/`, the `code/` links are remade in the container, stage 2 -> `result.h5` -> `score.json` works.
**9 min** wall time (solver 455 s: gtol reached, 4 outer / 443 inner iterations, violation 0). Result: mean B.n
3.79e-4 (max 1.43e-3), feasible, unlinked, only L active (kappa 0.68, d_cc 1.37, d_pc 1.63 of the bounds); currents
0.88-1.10 of the mean. Records harvested to `runs/QA/arc4/nocap/s0/`. At ~9-15 min per run, s1_QA is ~25 A100-h and
s1_QH (maxiter 1600) more; on Modal, in parallel, a few hours of wall time.
