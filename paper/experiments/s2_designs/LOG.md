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
