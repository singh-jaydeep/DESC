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
| 2026-11-30 18:46:46 | 19:00:03 | B/2b_gate_trace | 0 (cloud) |
| 2026-11-30 19:00:04 | 19:05:45 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:06:18 | 19:11:44 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:12:52 | 19:18:21 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:32:46 | 19:36:34 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:37:08 | 19:40:50 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 19:41:52 | 19:45:32 | B/2c_final_repair/repair | 1 (cloud) |
| 2026-11-30 20:00:04 | 21:30:55 | F/3_single_stage/from_k4 | 0 (cloud) |
