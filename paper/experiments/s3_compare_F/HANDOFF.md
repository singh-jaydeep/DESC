# Handoff: s3_compare_F (planar vs hinged vs free coils on design F), 2026-11-30

**Mission.** On the rebuilt design F (fold-60 rung, its final equilibrium), compare three coil classes at equal bounds
(`gil_qa_a0p12.json`) from cold starts, 4 seeds each: how much of the free coils' B.n the hinged coils recover against
planar coils (recovery R = log(planar/hinged) / log(planar/free)), and whether the planar coils hold nested surfaces.
Spec: `EXPERIMENTS.md` section 3. Read the board's "For the agents" section first.

**Bounds rounded (2026-11-30)**: every bounds file now holds nice values (nearest 2 significant figures; `inputs/README.md`). `PROBLEMS.md` here was built from the unrounded values: **redo the dry builds and `problems.py` before confirming settings with the user.**

## State

- **Blocked on s2**: needs `../s2_designs/runs/F60/5_fb14/eq_fb.h5` (s2 step 5). Watch the board's s2 row.
- Drivers ready: `build_starts.sh`, `run.sh`, `trace.sh`; prototyped on the poster's F (LOG.md): hinged starts are
  built with both hinges at each coil's z = 0 crossings (`code/z0_hinges.py`), so `--fix-hinge-z 0` moves nothing
  (an earlier lens fit put hinges 12 cm off z = 0 and broke d_pc).
- Decided: seeds = perturbed shapes (seed 1 circles r/a 3.4, seeds 2-4 in-plane 0.5 a perturbations of them); trace
  offsets 0.01-0.15 m; bounds `gil_qa_a0p12.json` for every arm.

## Next, in order (once F60's equilibrium exists)

1. **Starts** (CPU, one at a time, ~minutes each):
   ```
   bash paper/experiments/s3_compare_F/build_starts.sh       # -> inputs/starts/compare_F_rebuilt/s1..s4/
   ```
   Look at them: `python paper/experiments/tools/plot_starts.py` (see s1/s4 for the pattern) and a render
   (`render` in common.sh, as `s4_jorge/render.sh starts`); every start must be unlinked. Show the user.
2. **Dry builds and the problem cards**: `DRY=1 bash run.sh`, `python paper/experiments/tools/problems.py
   paper/experiments/s3_compare_F`, read `PROBLEMS.md`; confirm the settings with the user.
3. **Runs**: `bash run.sh` (12 stage-2 runs, maxiter 800; then `runs/summary.json`). No Modal job exists: add
   `s3_<arm>_s<k>` to `cloud/jobs.py` (as s1's), or the cluster. A run that ends linked or crashed is reported, not hidden.
4. **Render every best result and look**; then `bash trace.sh` (each arm's best).
5. Report to the user: best of 4 per arm with the spread, R, the plain ratios, nested surfaces per arm.

## References (comparison, not target)

Poster, on E's equilibrium: planar N 8 1.98e-2, hinged 5.9e-5, free 3.1e-5 (planar ~300x worse; hinged within 1.9x of
free; R = 0.89). The design point (F60's own polished coils on this equilibrium) comes from s2.

## Deliverables

`findings.md`: the arm table (best and spread), R, the traces, the renders looked at.
