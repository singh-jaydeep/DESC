# tools/: the one real copy of every script the experiments run

Rule: a file in `tools/` is a **script a driver runs**; a file in `tools/lib/` is a **module those scripts import**
(never run directly). Each experiment's `code/` folder links the scripts it runs (`check_code.py` keeps the links
right); its drivers call them as `$CODE/<script>`. Edit a script here or through any `code/` link: it is the same file.

## Scripts

| script | what | used by |
|---|---|---|
| `stage2.py` | stage-2 coil optimization on a fixed equilibrium (lsq-auglag-composite, hard bounds) | s1, s2 step 4, s3, s4 |
| `single_stage.py` | equilibrium and coils together, weighted least squares with continuation in boundary modes | s2 step 3 |
| `free_boundary.py` | vacuum free-boundary solve with fixed coils, then physics and coil scores | s2 steps 2c, 5 |
| `run_na2.py` | the near-axis optimization: QS near-axis field and two-face coils together | s2 step 1 |
| `cont.py` | prints the `run_na2.py` command that continues a saved near-axis state (ORDER=2 fallback) | s2 step 1 |
| `score_fb.py` | near-axis state -> DESC coils and equilibrium -> the coils' free boundary, shells with repair | s2 step 2 |
| `trace_lines.py` | field lines of a coilset: axis, surface fit per line (nested?), zoomed plot | s2 2b, s3, s4 |
| `zoom_poincare.py` | 600-turn Poincare sections in bands of start offsets (island chains) | s2 2b, s4 |
| `make_metrics.py` | a design's metrics.json, METRICS.md and figures from its data/ folder | s2 step 6 |
| `make_start.py` | a first coilset for an equilibrium (circles, or fitted from coils: planar, XYZ, arcs), and its check | starts (s1, s3, s4) |
| `flatten_coils.py` | a MixedCoilSet of arcs -> one CoilSet(NFP, sym), checked to round-off | starts, s2 step 2 |
| `perturb_coils.py` | the seeds: a coilset's shape moved by a set maximum displacement | starts, s2 step 4 |
| `z0_hinges.py` | hinge parameters at each coil's z = 0 crossings (two-face arcs with both hinges on z = 0) | s3 starts |
| `score_coils.py` | one coilset's dense check and B.n on a fixed equilibrium (every start and every faces run) | s1, s4 |
| `view.py` | self-contained 3D HTML of coilsets on a plasma (opens offline) | s4 renders, any result |
| `arm_summary.py` | best of seeds per arm, the spread, the recovery ratio R | s3, s4 |
| `plot_starts.py` | small-multiples figure of starts (`<experiment>/starts_figs/`) | s1, s4 |
| `problems.py` | `<experiment>/PROBLEMS.md` from the dry builds | every experiment |
| `check_code.py` | checks (`--fix`: makes) every experiment's `code/` links | maintenance |

`make_start.py` and `view.py` come from the poster's `coil_sandbox` (ported 2026-11-30; same outputs, verified
bit-identical on two stored starts).

## lib/

| module | what |
|---|---|
| `dense_check.py` | equilibria, bounds, and the dense check of a coilset (L, kappa, d_cc, d_pc, linking, B.n) |
| `device.py` | picks the JAX device from `--device` before DESC is imported |
| `bdry_repair/` | re-labels a creased boundary poloidal angle and re-solves the interior (its README) |
| `experimental.py` | diagnostic objectives (link guard, pair rows); off in the paper method |
| `near_axis/` | the near-axis modules and vendored pyQSC behind `run_na2.py`, `score_fb.py` (its README) |
| `poster_common.py`, `convexity.py`, `planarity.py`, `viewer_template.html` | what `make_start.py` and `view.py` need (the poster's `sandbox/`) |
