# s2_designs launch log

Rows are appended by `common.sh` (`run_step`); notes in between are written by hand: what was looked at, what was
chosen and why.

| start | end | step | exit |
|---|---|---|---|

**2026-11-19, dry builds on the poster's design F** (prototype, `runs/_dry/`, before the rebuilt states exist):

- Polish (step 4, `EQ=... FROM=... DRY=1 4_polish.sh F`): the three starts build; the poster's F coils start at
  d_cc 0.68 and L 1.09 of `gil_qa_a0p12.json` (the near-axis continuation is what should fix that), and 57,703 of
  80,000 coil-coil slots are active at that start (inside k, 1.4x headroom; the rebuilt coils will differ).
- Single stage (step 3, `FROM_FB=... DRY=1 3_single_stage.sh F`): the plasma-coil rows' gap computed at build
  (`--pc-gap` unset, as the spec says) is a worst case from the boundary's peak curvature (51 /m on F) and the plasma
  cell size: 111.7 mm = 94% of d_pc on LinearGrid(40, 40) (every row reads violated; DESC warns), 20.9 mm (17.5%) on
  96 x 96, 11.2 mm (9.4%) on 128 x 128. Coil-coil gap 1.08 mm (1.8%), 12,768 of 40,000 slots active.
- How far off is a node minimum really? Poster B and F coils vs their boundaries, node minimum on LinearGrid(M, M)
  over the full torus against the dense check (256 x 1024): F 0.10 / 0.08 / 0.01 mm, B 0.23 / 0.08 / 0.00 mm at
  M = 32 / 64 / 128 (d_pc ~ 120 mm). The closest approach sits where the boundary curves gently, so the worst-case
  gap overstates the real error ~500x. Consequences: the polish's hard minimum on 32 x 32 is fine as specified; for
  the single stage the open choice is the gap (to the user, 2026-11-19).
- Decided (user, 2026-11-19): single stage with `--pc-gap 0.002` on 40 x 40 (the poster's setting), in
  `3_single_stage.sh` and EXPERIMENTS.md 2.3.
- Decided (user, 2026-11-19): **first-order near-axis first.** Step 1 is now a cold first-order start under the paper
  bounds with a minimal flag set (`1_near_axis.sh`); the saved second-order states are the fallback (`ORDER=2`),
  used only if the gate after step 2 fails (EXPERIMENTS.md 2.1). Step 2 already used first-order information only.
| 2026-11-20 11:57:41 | 12:04:54 | B/1_near_axis | 0 |
| 2026-11-20 12:05:03 | 12:14:29 | F/1_near_axis | 0 |

**2026-11-20, step 1 (first-order near axis, cold start, `1_near_axis.sh B|F`)**, CPU, 7 min (B) / 10 min (F):

| design | iota (target) | max dB (T) | max dG/G | elongation | d_pc | d_cc | kappa | L | status |
|---|---|---|---|---|---|---|---|---|---|
| B (4 coils/hp) | 0.2998 (0.30) | 1.57e-3 | 1.13% | 4.04 | 1.372 | 1.000 | 1.000 | 1.000 | maxiter 600 reached |
| F (5 coils/hp) | 0.4197 (0.42) | 1.24e-3 | 0.97% | 4.14 | 1.000 | 1.000 | 1.000 | 1.000 | maxiter 600 reached |

Margins are value / bound against `gil_qa_a0p12.json` (penalties: active bounds sit at 1.000; d_pc is to the
near-axis surface r = 0.12 m). The field fit matches the poster's first-order cold start (`refs/s1_qa2_z0_s2`:
1.74e-3, 1.05%). Neither run met a convergence test within 600 iterations (the reference used 400); the gate after
step 2 judges whether that matters.
| 2026-11-20 13:22:38 | 15:36:18 | B/2_fb12 | 0 |
| 2026-11-20 15:36:28 | 16:01:09 | F/2_fb12 | 1 |
| 2026-11-20 18:29:28 | 12:42:51 | F/2_fb12 | 0 |

### 2026-11-30: step 2 results and the gate check (hand notes)

F's step 2 crashed at 16:01 on 11-20 (CUDA illegal address at the start of shell k = 4; `stdout_crash1.log`) and was
resumed from shell 2 with the identical command; the laptop slept during shell 4, which then finished on 11-30.

Scores after fb12 (`runs/<D>/2_fb12/score.json`; margins vs `gil_qa_a0p12.json`, dense check):

| | B | F |
|---|---|---|
| A (target 6.6-7.6) | 7.70 | 7.51 |
| iota axis / edge (window: B edge > 0.22, F > 0.36) | 0.296 / 0.218 | 0.383 / 0.380 |
| QS Boozer rho .25/.5/.75/1 | 0.45 / 1.0 / 1.9 / 3.1 % | 0.29 / 0.86 / 2.0 / 4.2 % |
| B.n rms / max (shell k = 12) | 1.37e-3 / 1.28e-2 | 4.08e-3 / 1.90e-1 |
| d_pc / d_cc / kappa / L | 1.45 / 1.00 / 1.025 / 1.000 | 1.17 / **0.796** / 1.029 / 1.000 |

- **F's d_cc 0.796 is real, and it comes from step 1, not the conversion.** `convert.to_desc_coils` is exact (each
  DESC coil within 0.9 mm of the near-axis polyline, the chord sagitta). `run_na2.py`'s d_cc row measures node to node
  with 80 segments per arc (nodes ~2.2 cm apart): its minimum is 0.0600 m on F, but the densified polylines come within
  0.0477 m (pairs 0-1 at phi 5 deg, z -0.04, and their images). The optimizer parked nodes at the bound while the
  curves pass closer between them. B happened not to (dense 0.0600). kappa (1.03) is likewise node-sampled. Step 3's
  rows are dense (`--coil-grid-n 300`), so the single stage starts infeasible on d_cc and must restore it.
- **Neither final boundary is healthy.** `score_fb.py` repairs before each shell, never after the last; lib/bdry_repair
  health (area min/median >= 0.30, curvature <= 300 /m, sqrt(g) > 0.05): B 0.066 / 1169 /m / +0.02 at the edge,
  F 0.004 / 3.2e5 /m / -0.02 (a crease; F's peak B.n 0.19 sits on it). `2c_final_repair.sh` repairs and re-scores
  (scores only; step 3 repairs its own start).
- The score_fb Poincare plot starts lines out to rho 1.1 and autoscales: unreadable. `2b_gate_trace.sh`: trace_lines.py
  from the axis to past the edge (outboard edge at phi = 0 is 0.075 m (B) / 0.073 m (F) from the axis), plus a zoom.
  The coils' own axis at phi = 0 is R 1.1852 (B), vs 1.1971 in the free-boundary equilibrium.
| 2026-11-30 13:09:36 | 13:45:48 | B/2b_gate_trace | 143 |
| 2026-11-30 18:46:46 | 19:00:03 | B/2b_gate_trace | 0 (cloud) |
| 2026-11-30 19:00:04 | 19:05:45 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:06:18 | 19:11:44 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:12:52 | 19:18:21 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:32:46 | 19:36:34 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:37:08 | 19:40:50 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:41:52 | 19:45:32 | B/2c_final_repair/repair | 1 (cloud) |

### 2026-11-30: GATE after step 2 (EXPERIMENTS.md 2.1), report

Field lines of the step-2 coils (`2b_gate_trace`, Modal A100, 150 transits, surface fit; nested if relative
residual < 5e-3; outboard edge at phi = 0 is ~0.074 m from the axis):

| offset (m) | 0.01 | 0.02 | 0.03 | 0.04 | 0.05 | 0.06 | 0.065 | 0.07 | 0.075 |
|---|---|---|---|---|---|---|---|---|---|
| B iota | .297 | .290 | .281 | .270 | .258 | .243 | .235 | .226 | .222 |
| B residual | 4e-6 | 3e-6 | 2e-6 | 3e-6 | 5e-6 | 7e-5 | **1.9e-2** | 9e-4 | **0.13** |
| F iota | .416 | .409 | .400 | .389 | .375 | .360 | .353 | .347 | lost |
| F residual | 1e-5 | 8e-6 | **2.0e-2** | 1e-5 | **9.8e-3** | 8e-4 | **5.2e-2** | **8.2e-3** | lost |

Equilibria (DESC <|F|>_vol / <|grad(B^2/2mu0)|>_vol; iota at rho 0, .25, .5, .75, 1):

| eq | force | iota |
|---|---|---|
| B fb12 final | 1.1e-2 | .296 .280 .257 .240 .218 (matches the traced lines) |
| F fb12 shell k2 | 5.4e-4 | .366 .362 .349 .332 .313 |
| F fb12 shell k4 | 1.9e-3 | .393 .387 .374 .357 .334 (closest to the traced lines) |
| F fb12 shell k6 | 3.0e-2 | .471 .453 .401 .353 .369 (broken) |
| F fb12 shell k8 = final | -3.0e-2 (negative Jacobian) | .383 .366 .345 .351 .380 (broken) |
| F after 2c repair | 3.0e-2 | .279 .293 .317 .346 .400 (inherits the broken boundary) |

Verdicts:
- **B passes, narrowly.** Nested to 0.070 of 0.075 m (93%), one thin island layer at 0.065 (iota 0.235 ~ 4/17); edge
  iota 0.218 (eq) / 0.222 (traced) vs the window > 0.22; A 7.70 vs 6.6-7.6; QS 0.45/1.0/1.9/3.1 %; coils feasible
  (kappa +2.5% over, node-sampled). The final repair (2c) failed for B (DESC's automatic continuation gave up even on
  the fixed-label refit); the edge is only marginally creased (sqrt(g) +0.02), so B goes to step 3 from 2_fb12 as is
  (single_stage --repair-steps tries again and keeps the eq if it fails). Step 3 has --iota-min 0.22, --A-max 7.6.
- **F fails as a step-2 product.** (1) The coils' field crosses iota = 2/5 inside the plasma and breaks there
  (0.03 m), with more broken lines at 0.05, 0.065, 0.07, and nothing survives past ~0.07 m: there is no coil flux
  surface where the free boundary is asked to put the edge. (2) So the free boundary diverged after shell 4 (crease
  repairs, then force error 3e-2 and an inverted Jacobian); the "final" scores of F's step 2 are not meaningful.
  (3) d_cc 0.80 (node-sampled near-axis rows). Root cause: the first-order near-axis fit only controls the field on
  the axis; iota falls from 0.42 to ~0.35 across the plasma, through 2/5.
| 2026-11-30 14:53:20 | 15:02:49 | B/2b_gate_trace | 0 |
| 2026-11-30 15:02:49 | 15:14:32 | F/2b_gate_trace | 0 |
| 2026-11-30 20:00:04 | 21:30:55 | F/3_single_stage/from_k4 | 0 (cloud) |
| 2026-11-30 16:31:31 | 16:37:54 | F/3b_trace/from_k4 | 0 |
| 2026-11-30 16:37:54 | 16:44:40 | B/3b_trace/base | 0 |

### 2026-11-30: step 3 (single stage, Modal A100) and its field-line check (3b_trace.sh)

User's choice after the gate: F from free-boundary shell 4 (`FB_EQ=eq_fb_k4.h5`, variant `from_k4`) before any
second-order fallback; B from 2_fb12 (`base`). Both 6 continuation steps, ~1 h each, one attempt.

| | B base: start -> k6 | F from_k4: start -> k6 |
|---|---|---|
| QS % rho .25/.5/.75/1 | 0.45/1.02/1.87/3.14 -> **0.47/0.46/0.72/1.35** | 0.26/0.82/1.80/3.24 -> **0.66/0.63/1.04/1.96** |
| B.n mean / max | 1.16e-3 / 1.28e-2 -> 1.05e-3 / 5.9e-3 | 4.1e-3 -> 1.69e-3 / 1.04e-2 |
| A | 7.70 -> 7.61 (cap 7.6) | 7.40 -> 7.56 |
| iota (equilibrium) | 0.218-0.296 -> 0.2196-0.226 | 0.334-0.393 -> 0.357-0.387 |
| coils, value/bound | L 1.001, kappa 1.001, d_cc 1.018, d_pc 1.46 | L 1.002, kappa 1.001, d_cc 1.006 (from 0.80), d_pc 1.43 |

The cost is dominated by QS (tau 0.15 x the start): the optimizer held B.n and cut QS 2-3x at rho >= .5, with kappa and
d_cc pinned on their bounds from k = 3 on. F's k = 1 went into restoring d_cc (cost 3.1e4 -> 234).

Field lines of the k6 coils (trace_lines, 150 turns, nested = surface-fit residual < 5e-3):
- **F: the 2/5 islands are gone.** Traced iota 0.381 (axis) -> 0.343 (0.075 m), monotonic, never 0.40. Every line to
  0.08 m nested (residuals <= 1e-3); the edge is 0.067 m from the coils' axis at phi = 0, so the surfaces extend past
  the boundary; the first chain is at 0.085 m, outside. Edge iota (traced) ~0.349 vs the floor 0.36 (the equilibrium
  says 0.357). So first order + shell 4 + single stage works; no second-order fallback needed.
- **B: nested to 0.09 m (edge 0.082 m) with one thin island chain at 0.065 m, iota 0.222 = 2/9** (the flattened iota
  profile put 2/9 inside; nested on both sides). Traced iota 0.244 -> 0.214 at the edge, below the 0.22 floor, while
  the equilibrium says 0.2196-0.226: the equilibrium and the coil field differ by ~0.02 on axis.
Open for step 4 / the user: B's 2/9 chain and edge iota; F's edge iota and core QS (0.66% vs 0.26% at the start).

### 2026-11-30: step 3 accepted (user); open items for step 4

- Bounds check: `gil_qa_a0p12` vs the poster's `fa_qa2_a0167`: L 8.7% tighter, d_cc 49% tighter, d_pc 19% looser,
  kappa 64% looser (plasmas of the same size, a 0.121-0.126 m). The poster coils fail the paper bounds (L 1.095,
  d_cc 0.68-0.76); the rebuilds sit on L and kappa.
- **B.n gap**: dense-check mean B.n after step 3: B 8.6e-4, F 1.55e-3, vs the poster's final 7.8e-5, 5.8e-5 (11x, 27x).
  Not yet like for like (no polish yet; tighter L and d_cc active). Step 4 measures how much the polish recovers;
  report it to the user.
- B: thin 2/9 chain at 0.065 m; traced edge iota 0.214 (floor 0.22). F: traced edge iota 0.349 (floor 0.36); core QS
  0.66% (start 0.26%).
- Renders: `runs/renders/{B,F}_{step3,poster}.html` (local), `step3_vs_poster.png`.

## 2026-11-30: bounds rounded

`gil_qa_a0p12.json` rounded to nice values (user): L 3.6 (unchanged), kappa 16.667 -> 17, d_cc 0.05976 -> 0.06,
d_pc 0.11952 -> 0.12; `1_near_axis.sh`'s flags to match. Steps 1-3 ran at the old values, which are equal or tighter
on every bound, so they stand (step-3 coils: d_cc 1.014 / 1.002 of the new bound for B / F, kappa 0.98 / 0.98).
Step 4 onward uses the rounded file.

## 2026-11-30: single-stage weights as plain weights

`single_stage.py` now takes plain DESC weights (`--w-*`) instead of tolerances (`--tau-*`, weight 1 / (tau x
scale)). Step 3 (B base, F from_k4) ran with the tau form; its effective weights were B.n 318.3, QS 177.9 (B) /
175.5 (F) per surface, A 14.08, iota 454.5 (B) / 277.8 (F), V 683.8 (B) / 705.6 (F), L 27.78, kappa 23.41,
d_cc 1673, d_pc 836.7, fold 55.13 (F), band 100. The driver now carries them rounded to 2 significant figures
(320, 180, 14, 450 / 280, 700, 28, 23, 1700, 840, 55, 100: every change <= 2.6%), so a rerun of step 3 would not
be bit-identical to the accepted runs. EXPERIMENTS.md 2.3 lists both.

### 2026-12-08: step 4 settings (dry builds with the rounded bounds)

- Dry builds of `4_polish.sh B` and `F from_k4` with the rounded `gil_qa_a0p12` (L 3.6, kappa 17, d_cc 0.06,
  d_pc 0.12), all 6 exit 0; PROBLEMS.md regenerated. Starts (dense check): B bn 8.62e-4, L 1.0011, kappa 0.981,
  dcc 1.014, dpc 1.454; F bn 1.55e-3, L 1.0016, kappa 0.982, dcc 1.002, dpc 1.423 (pert: dcc 0.994). Only L is
  over, by 0.1-0.2%.
- **F's coil-coil rows overflowed**: 147584 in band at the start against k 80000 (the build does not warn; the
  top-k keeps the closest). F now `--cc-k 200000` (B stays 80000: 30526 in band).
- **Decision (user): no current band in the polish** ("the coil current constraint seems unnecessary"): only the sum
  of the currents is fixed. The single stage keeps its band. EXPERIMENTS.md 2.2 item 5 and 2.3; `4_polish.sh`.
- Kept as specified (user: "fine as written"): plasma-coil hard minimum on 32 x 32 (the starts sit at 1.42-1.45 of
  d_pc, so the s1 kink stall, which needs a binding d_pc, is unlikely), no link guard (polish from converged coils;
  the guard's rows would change x_scale, which chose the basin in 8a).
- Modal jobs `s2_polish_B`, `s2_polish_F` (group `s2_polish`; three starts one after another per design).
| 2026-12-08 16:59:55 | 17:06:52 | F60/4_polish/jac | 0 (cloud) |
| 2026-12-08 17:06:52 | 17:09:57 | F60/4_polish/ones | 1 (cloud) |
| 2026-12-08 17:10:06 | 17:17:15 | F60/4_polish/pert | 0 (cloud) |
| 2026-12-08 17:21:22 | 17:35:46 | F60/4_polish/ones | 0 (cloud) |

### 2026-12-08: step 4 results (Modal A100, commits 42a4c3f9b / 73a40a34f)

- First launch: the `ones` starts (both designs) failed at once: `--options '{"x_scale": 1.0}'` reached lsq_composite as
  a solver option ("Unknown options: ['x_scale']"). Fixed in stage2.py (x_scale taken out of --options and passed to
  Optimizer.optimize; 73a40a34f), checked locally (3 iterations, different optimality scale), and the two `ones`
  reran alone (jac, pert DONE). The 8a basin study must have set x_scale another way.
- Memory check before launch: F at `--cc-k 200000`, 5 iterations on the laptop GPU: peak 4.5 GB GPU, 4.9 GB host.
- Results (every start gtol, unlinked; margins value/bound; feasible at 1%):

| rung | start | B.n mean | B.n max | L | kappa | dcc | dpc | outer / inner | s |
|---|---|---|---|---|---|---|---|---|---|
| B | (step 3) | 8.622e-4 | 5.71e-3 | 1.0011 | 0.981 | 1.014 | 1.454 | | |
| B | jac | 8.637e-4 | 5.51e-3 | 1.0000 | 1.001 | 1.017 | 1.455 | 15 / 38 | 214 |
| B | ones | 8.637e-4 | 5.51e-3 | 1.0000 | 1.002 | 1.017 | 1.455 | 7 / 85 | 281 |
| B | pert | 8.637e-4 | 5.51e-3 | 1.0000 | 1.001 | 1.017 | 1.454 | 7 / 31 | 174 |
| F60 | (step 3) | 1.546e-3 | 9.93e-3 | 1.0016 | 0.982 | 1.002 | 1.423 | | |
| F60 | jac | 1.5445e-3 | 1.01e-2 | 1.0000 | 1.002 | 1.010 | 1.413 | 13 / 66 | 325 |
| F60 | ones | 1.5445e-3 | 1.01e-2 | 1.0000 | 1.002 | 1.010 | 1.414 | 11 / 293 | 772 |
| F60 | pert | 1.5445e-3 | 1.01e-2 | 1.0000 | 1.002 | 1.010 | 1.414 | 15 / 67 | 342 |

- **One optimum per design**: the three starts agree to 4 digits. The polish only removes the 0.1-0.2% length excess;
  B.n does not move. Coils moved from step 3 by mean 2.5-3.1 mm, max 13.7 mm (B); mean 6.2-6.8 mm, max 33 mm (F);
  overlaid on the step-3 coils they are indistinguishable at plot scale (scratchpad PNG; `render.sh step4` writes
  `runs/renders/{B,F60}_step4.html`). Currents without the band: 0.91-1.24 (B), 0.89-1.12 (F) of the mean.
- Active at the optimum: L and kappa (B, F), dcc too (F jac, ones). d_pc is far from binding (1.41-1.45).
- **Gap to the poster unchanged**: poster 7.8e-5 (B), 5.8e-5 (F); now 11x (B) and 27x (F). Step 4 recovers none of
  it. Reported to the user before step 5.
- **Decision (user, 2026-12-08)**: the polish changes nothing that matters ("fine without the polish"); step 5 takes
  the jac polish of each design (= the step-3 coils within millimetres, L exactly at its bound). Modal jobs
  `s2_fb14_B` (`5_fb14.sh B jac base`), `s2_fb14_F60` (`5_fb14.sh F60 jac from_k4`), group `s2_fb14`.
  free_boundary.py has no dry mode (the driver passes no build-only flag), so no dry build for step 5. (The harvest
  had appended the 2026-11-30 cloud rows a second time; duplicates removed.)
| 2026-11-30 18:46:46 | 19:00:03 | B/2b_gate_trace | 0 (cloud) |
| 2026-11-30 19:00:04 | 19:05:45 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:06:18 | 19:11:44 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:12:52 | 19:18:21 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:32:46 | 19:36:34 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:37:08 | 19:40:50 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:41:52 | 19:45:32 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 20:00:04 | 21:30:55 | F/3_single_stage/from_k4 | 0 (cloud) |
| 2026-12-08 16:59:55 | 17:06:52 | F60/4_polish/jac | 0 (cloud) |
| 2026-12-08 17:06:52 | 17:09:57 | F60/4_polish/ones | 1 (cloud) |
| 2026-12-08 17:10:06 | 17:17:15 | F60/4_polish/pert | 0 (cloud) |
| 2026-12-08 17:21:22 | 17:35:46 | F60/4_polish/ones | 0 (cloud) |
| 2026-12-08 17:45:35 | 18:11:43 | B/5_fb14 | 0 (cloud) |

### 2026-12-08: step 5 (Modal A100, 25 min each; jac polish coils)

| | A | iota min .. max | QS Boozer rho .25 / .5 / .75 / 1 | coil B.n rms | neg Jacobian |
|---|---|---|---|---|---|
| B step 3 (basis 12) | 7.612 | 0.2196 .. 0.2261 | .0047 / .0046 / .0072 / .0135 | | |
| **B step 5 (basis 14)** | **7.824** | **0.2150 .. 0.2440** | .0044 / .0045 / .0071 / .0130 | 9.1e-6 | 0 / 0 |
| F step 3 | 7.558 | 0.3566 .. 0.3872 | .0066 / .0063 / .0104 / .0196 | | |
| **F60 step 5** | **7.604** | **0.3486 .. 0.3821** | .0064 / .0064 / .0108 / .0197 | 1.9e-5 | 0 / 0 |

- Both converged (xtol), Poincare plots nested to the boundary on all six cuts, no visible chains. Coils (dense):
  L 1.000, kappa 1.001, dcc 1.017 (B) / 1.010 (F), dpc 1.47 / 1.42.
- QS within 5% of step 3 at every radius. **Outside the design windows by a little**: B iota edge 0.215 (floor 0.22),
  A 7.82 (window [6.6, 7.6]); F iota edge 0.349 (floor 0.36; 1/3 at 0.333), A 7.60. Step 3 was already at the edge
  (B 0.2196, 7.61; F 0.3566). B's iota profile changed shape at basis 14 (axis 0.226 -> 0.244). Reported to the user.
- The harvest again replaced the accepted 2b_gate_trace records with the Volume's older copies; restored from git.
- **Step 5 accepted (user, 2026-12-08)**, iota and A misses noted for findings. Step 6 prepared for Modal (group
  `s2_metrics`): the zoomed edge trace of the final coils (`FINAL=<RUNG> POLISH=jac 3b_trace.sh`, new option,
  -> `runs/<RUNG>/6b_trace/`), then `6_metrics.sh <RUNG> jac`. F60's `5_fb14/eq_fb.h5` is ready for s3.
| 2026-11-30 18:46:46 | 19:00:03 | B/2b_gate_trace | 0 (cloud) |
| 2026-11-30 19:00:04 | 19:05:45 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:06:18 | 19:11:44 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:12:52 | 19:18:21 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:32:46 | 19:36:34 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:37:08 | 19:40:50 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:41:52 | 19:45:32 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 20:00:04 | 21:30:55 | F/3_single_stage/from_k4 | 0 (cloud) |
| 2026-12-08 16:59:55 | 17:06:52 | F60/4_polish/jac | 0 (cloud) |
| 2026-12-08 17:06:52 | 17:09:57 | F60/4_polish/ones | 1 (cloud) |
| 2026-12-08 17:10:06 | 17:17:15 | F60/4_polish/pert | 0 (cloud) |
| 2026-12-08 17:21:22 | 17:35:46 | F60/4_polish/ones | 0 (cloud) |
| 2026-12-08 17:45:35 | 18:11:43 | B/5_fb14 | 0 (cloud) |
| 2026-12-08 19:03:38 | 19:14:13 | F60/6b_trace | 0 (cloud) |
| 2026-12-08 19:14:13 | 19:24:32 | F60/6_metrics | 1 (cloud) |
| 2026-12-08 19:25:13 | 19:35:13 | F60/6_metrics | 1 (cloud) |
| 2026-12-08 19:43:04 | 19:53:28 | F60/6_metrics | 1 (cloud) |

### 2026-12-08: step 6 (edge trace on Modal; metrics eq/coils/trace on Modal, transport/figures/md on the laptop)

- Modal: transport failed in both jobs (`NotImplementedError: MLIR translation rule for primitive 'nufft2' not found
  for platform cuda`: the image's jax-finufft has no GPU build), figures then crashed; Modal retried twice. Ran
  `make_metrics.py --stages transport,figures,md` locally (laptop jax-finufft 1.3.1 has cuda; data/ links recreated,
  the harvest does not copy them). The harvest replaced the accepted 2b_gate_trace records again; restored.
- Edge trace (`6b_trace/`, 13 lines, 150 transits): B nested except a thin 2/9 chain at 0.065-0.070 m (step 3 had it at
  0.065 m), smooth from 0.075 m on; F60 nested to 0.080 m (past the edge), 1/3 between 0.080 and 0.085 m (outside),
  one line at 0.020 m on 3/8 (iota 0.3748; step 3 had iota 0.378 there).
- Dense trace (80 lines x 2000 periods): all confined, no island candidates in either design; |iota_traced - iota_eq|
  <= 3.9e-4 (B), 2.8e-4 (F60). Rationals inside: B 4/17, 2/9; F60 8/21, 3/8, 4/11, 6/17.
- Against the poster's final designs (`DESC2-poster/coil_sandbox/from_axis/final/design{B,F}/METRICS.md`):

| | A | iota axis / edge | QS L2 % rho .25/.5/.75/1 | eps_eff hi .25/.5/.75 | B.n rms / max |
|---|---|---|---|---|---|
| B poster | 7.26 | 0.237 / 0.218 | 0.23 / 0.28 / 0.49 / 0.90 | 6.4e-4 / 6.7e-4 / 1.3e-3 | 8.7e-6 / 4.2e-5 |
| **B paper** | 7.82 | 0.244 / 0.215 | 0.44 / 0.45 / 0.71 / 1.30 (1.9 / 1.6 / 1.4 / 1.4x) | 1.9e-3 / 1.5e-3 / 2.7e-3 (3.0 / 2.2 / 2.1x) | 9.1e-6 / 3.2e-5 |
| F poster | 7.59 | 0.383 / 0.351 | 0.27 / 0.32 / 0.49 / 0.97 | 7.0e-4 / 7.4e-4 / 1.6e-3 | 3.8e-5 / 2.8e-4 |
| **F60 paper** | 7.60 | 0.382 / 0.349 | 0.64 / 0.64 / 1.07 / 1.96 (2.4 / 2.0 / 2.2 / 2.0x) | 1.8e-3 / 1.8e-3 / 3.9e-3 (2.5 / 2.4 / 2.4x) | 1.9e-5 / 9.1e-5 |

  The poster's edge iota is under the same floors (B 0.218, F 0.351). **QS L2 is 2.0-2.4x the poster's for F60 at
  every radius** (the spec's "~2x at any radius" regression line) and 1.4-1.9x for B; eps_eff 2-3x. B.n of the
  final coils on the free boundary is equal (B) or 2-3x better (F). Reported to the user.

### 2026-12-08: designs accepted, findings.md (user)

- User: "accept the designs and write findings.md". No QS pass (step 3 with a larger `--w-qs`); the QS / eps_eff
  regression against the poster (1.4-2.4x / 2-3x) is recorded in `findings.md` with its cause (tighter bounds, L and
  kappa active from k = 3) and the window misses (B A 7.82; edge iota B 0.215, F60 0.349).
- Final coils looked at (`6_metrics/figures/coils.png`): tidy.
- Modal Volume: the accepted `2b_gate_trace/` records of B and F uploaded over the Volume's older copies
  (`modal volume put --force`, every file checked byte for byte), so later harvests leave them alone.
- Modal image: jax-finufft now built with CUDA (cloud/README.md "GPU nufft"; smoke_nufft passed at 4d5cafcf9), so
  step 6 transport runs on Modal from now on. The s2 numbers (laptop, same jax-finufft 1.3.1) stand.
