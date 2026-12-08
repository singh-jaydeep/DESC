# s2 designs B and F: findings (accepted 2026-12-08, user)

QA, NFP 2, two-face hinged coils (PiecewisePlanarArcCoil B = 2, M 5), every hinge on z = 0, vacuum; Gil QA bounds at
a = 0.12 m (`inputs/bounds/gil_qa_a0p12.json`: L <= 3.6 m, kappa <= 17 /m, d_cc >= 0.06 m, d_pc >= 0.12 m).
Pipeline (EXPERIMENTS.md 2): first-order NAE -> free boundary basis 12 -> single stage k 1..6 -> stage-2 polish ->
free boundary basis 14 -> metrics. Full record: `LOG.md`; per-design metrics: `runs/{B,F60}/6_metrics/METRICS.md`.

## Final designs

| | **B** | **F60** |
|---|---|---|
| coils per half period, fold cap | 4, none | 5, fold <= 60 deg |
| A (window [6.6, 7.6]) | **7.82** (above) | 7.60 |
| iota axis / edge (floor) | 0.244 / **0.215** (0.22, below) | 0.382 / **0.349** (0.36, below) |
| iota traced, axis -> edge | 0.2444 -> 0.2158 | 0.3818 -> 0.3493 |
| QS L2 % at rho .25 / .5 / .75 / 1 | 0.44 / 0.45 / 0.71 / 1.30 | 0.64 / 0.64 / 1.07 / 1.96 |
| eps_eff (hi) at rho .25 / .5 / .75 | 1.9e-3 / 1.5e-3 / 2.7e-3 | 1.8e-3 / 1.8e-3 / 3.9e-3 |
| free-boundary B.n / <\|B\|>, rms / max | 9.1e-6 / 3.2e-5 | 1.9e-5 / 9.1e-5 |
| stage-2 B.n mean / max (fixed step-3 eq, dense) | 8.64e-4 / 5.5e-3 | 1.54e-3 / 1.0e-2 |
| coil margins value/bound: L, kappa, d_cc, d_pc | 1.000, 1.001, 1.017, 1.47 | 1.000, 1.002, 1.010, 1.42 |
| active bounds | L, kappa | L, kappa, d_cc |
| coil currents (no band in the polish) | 0.91-1.24 of the mean | 0.89-1.12 of the mean |
| nested (dense trace, 80 lines x 2000 periods) | all confined to 1.08x the boundary; no island candidates | same |
| rationals inside (edge trace) | 4/17; 2/9 thin chain at 0.065-0.070 m | 8/21, 3/8 (one line at 0.020 m), 4/11, 6/17; 1/3 outside (0.080-0.085 m) |
| \|iota_traced - iota_eq\| max | 3.9e-4 | 2.8e-4 |

"Feasible" = the dense check at 1%; the METRICS.md verdict "FAILS L,kappa" is the strict check (kappa 1.001-1.002 of the
bound) and is not a violation at that tolerance.

## Against the poster designs

The poster's final designs (`DESC2-poster/coil_sandbox/from_axis/final/design{B,F}/METRICS.md`), scored by the same
metrics code:

| | A | iota axis / edge | QS L2 % .25 / .5 / .75 / 1 | eps_eff .25 / .5 / .75 | B.n rms / max (free bdry) |
|---|---|---|---|---|---|
| B poster | 7.26 | 0.237 / 0.218 | 0.23 / 0.28 / 0.49 / 0.90 | 6.4e-4 / 6.7e-4 / 1.3e-3 | 8.7e-6 / 4.2e-5 |
| B paper | 7.82 | 0.244 / 0.215 | 1.9 / 1.6 / 1.4 / 1.4x | 3.0 / 2.2 / 2.1x | 9.1e-6 / 3.2e-5 |
| F poster | 7.59 | 0.383 / 0.351 | 0.27 / 0.32 / 0.49 / 0.97 | 7.0e-4 / 7.4e-4 / 1.6e-3 | 3.8e-5 / 2.8e-4 |
| F60 paper | 7.60 | 0.382 / 0.349 | 2.4 / 2.0 / 2.2 / 2.0x | 2.5 / 2.4 / 2.4x | 1.9e-5 / 9.1e-5 |

- **Regression: QS is 1.4-2.4x worse than the poster, eps_eff 2-3x.** It was already there after step 3 and steps 4-5
  did not change it (QS within 5% of step 3).
- B.n of the final coils on their own free boundary is equal (B) or 2-3x better (F) than the poster's.
- The poster coils do not meet the paper's bounds (L 1.095 of the bound, d_cc 0.68-0.76): the paper rebuild has
  8.7% less coil length and 49% more coil-coil distance than the poster's bounds allowed, and the length and
  curvature bounds are active throughout. The stage-2 B.n on the fixed equilibrium stayed 11x (B) / 27x (F) above the
  poster's (7.8e-5, 5.8e-5) after the polish.
- The poster's edge iota is also just under the same floors (B 0.218, F 0.351).

## Trade-offs taken

1. **QS for feasibility under the tighter bounds.** Spec 2.2.7 asks to give up B.n for QS. The single stage did give
   up B.n (its cost was dominated by QS: QS fell 2-3x at rho >= .5 between the start and k = 6, B.n held), but
   with L and kappa pinned from k = 3 on it could not reach the poster's QS. A further QS pass (step 3 with a larger
   `--w-qs`) was offered and **declined by the user on 2026-12-08**; the designs are accepted as they are.
2. **No stage-2 polish in effect.** The three polish starts (jac, ones, pert) reached one optimum per design to 4
   digits. It only removed the 0.1-0.2% length excess and moved the coils by millimetres. Step 5 uses the jac polish
   (user: "fine without the polish").
3. **No current band in the polish** (user, 2026-12-08: "the coil current constraint seems unnecessary"); the
   currents stay within 0.89-1.24 of the mean anyway.
4. **Small misses on the design windows, accepted:** B's A 7.82 (window 7.6), and the edge iota of both designs
   (B 0.215 vs 0.22, F60 0.349 vs 0.36). Step 3 was already at the window edge; the basis-14 free boundary moved
   it. Both edges stay clear of the low-order rationals (B above 1/5, F60 above 1/3 = 0.333).
5. **F at the fold-60 rung only;** the tighter rungs F45 and F30 (2.2.2, optional) were not run.

## Renders looked at

- `runs/{B,F60}/6_metrics/figures/coils.png` (final coils): tidy; the faces are evenly spaced, nothing leans or
  intertwines. F60 has 5 coils per half period, B has 4.
- `runs/renders/{B,F60}_step4.html` (polish overlaid on step 3: identical at plot scale),
  `runs/renders/step3_vs_poster.png`, `runs/renders/{B,F}_poster.html`.
- Poincare plots: `runs/{B,F60}/6_metrics/figures/poincare.png`, nested to the boundary on every cut.

## Notes for s3 and the paper

- s3 starts from `runs/F60/5_fb14/eq_fb.h5` with the jac coils `runs/F60/4_polish/jac/result.h5`.
- eps_eff and Gamma_c were computed on the laptop (jax-finufft with CUDA, `nufft_eps` defaults of DESC at
  `ef9e018ae`); the Modal image's jax-finufft had no GPU build at the time.
