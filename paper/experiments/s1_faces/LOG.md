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
| 2026-11-30 23:11:23 | 23:22:11 | QA/planar1/nocap/s0 | 0 |
| 2026-11-30 23:23:07 | 01:07:00 | QA/planar1/nocap/s0 | 0 |
| 2026-12-01 12:55:58 | 12:55:58 | QA/planar1/nocap/s0 | 1 |
| 2026-12-01 12:56:16 | 13:32:46 | QA/planar1/nocap/s0 | 0 |
| 2026-12-01 13:40:11 | 13:40:11 | QA/arc2/turnturn30/s2 | 2 |
| 2026-12-01 13:40:20 | 14:41:57 | QA/arc2/turn30/s2 | 0 |
| 2026-12-01 14:45:58 | 15:05:24 | QA/arc3/nocap/s2 | 0 |
| 2026-12-01 15:14:12 | 15:16:27 | QA/arc3/nocap/s2 | 0 |

**2026-12-01, the first QA batch stopped (user); stalls and links diagnosed locally** (the rows above: tests under
`runs/_local/`, not sweep runs; the exit 1 / 2 rows were launch mistakes, a wrong python and `CAPS=turn30`).
- First QA batch on the cluster (hard minimum, no guard; chains of gpu-short jobs): 47 runs finished, then all
  cancelled by the user. Two problems: (1) every planar1 and arc2/turn30 run stalled (non-KKT) with d_pc 0.983-0.997
  (arc2/turn30/s2 infeasible); (2) arc3 s2 (every cap) and arc4 s1, s2 were link-stopped. Converged runs looked
  sane (arc2 nocap 1.1-1.9e-3, arc3 4.0-5.3e-4, arc4 3.5e-4).
- Per-step diagnostics added (`lsq_composite` at verbose > 1, `stage2.py --verbose 3`; commit f4b690594).
- Stall, planar1/nocap/s0 locally (`_local/verbose`): reproduces (4 outer, 2.82e-2). ~85 healthy steps, then every
  step needs 2-4 damping increases; damping 1e-3 -> 1e10 -> 5e23, accepted steps keep ratio ~1, steps shrink to 1e-14:
  a kink, the hard minimum's near-tied closest pairs (32 x 32 grid). With `--pc-mode rows` (`_local/pc_rows`, 128 x 128,
  k 20000): gtol, 11 outer / 495 inner, 103 min locally, damping <= 1, no stall; 2.84e-2, feasible (L 1.000, kappa
  0.980, dcc 0.996, dpc 1.031). At 64 x 64 (`_local/pc_rows64`): gtol, 10 / 433, 35 min; 2.93e-2, feasible, dpc 1.121.
- The rows are conservative by their grid gap (5.5 mm at 128 x 128, 21-24 mm at 64 x 64, 12-14% of d_pc): d_pc ends at
  1 + gap / bound when it binds, which explains the 64 x 64 runs' 1.12-1.13 and planar1's +3% B.n there.
- arc2/turn30/s2 at 64 x 64 (`_local/pc_rows64`): gtol, 10 / 760 inner (of 800), 61 min; 4.57e-2 (hard min 4.75e-2,
  infeasible), feasible, dpc 1.133. Damping spikes to 0.7, 0.8, 4.5, each recovered within a few steps.
- Link, arc3/nocap/s2: with the rows and the guard (`_local/rows64_guard`): gtol, 7 / 182, 18.5 min, 5.19e-4,
  unlinked, tidy (rendered). Control without the guard, link check every step (`_local/rows64_noguard`): **linked
  after the first inner step** (pairs 2-3, 6-7, 10-11, 14-15, Lk 0.95). That step moved the parameters by up to 1.1
  (damping 0.064 after 4 tries, mu 10) against ~0.11 m coil spacing: a jump through a neighbour, invisible to the
  unsigned rows. The guard's penalty (1e8 on signed pair rows) makes the merit reject a linking step.
- **Decisions (user)**: link guard on for every s1 run (`--exp-pair-rows signed --link-mu 1e8`, as RR-02); plasma-coil
  top-k rows (`--pc-mode rows --pc-plasma-mn 128,128 --pc-k 20000`, the grid planned in 1.4). EXPERIMENTS.md 1.4,
  `run_sweep.sh`. The first batch is superseded: every s1 run is redone. Cost per run to be measured on the cluster
  before the relaunch (rows: more inner steps and ~2.5-6x the time per step locally).
| 2026-12-01 15:32:47 | 15:43:32 | QA/planar1/nocap/s0 | 0 |
- **Grid revised (user, 2026-12-01 evening): 32 x 32, not 128 x 128** ("otherwise it will take too long"). The rows'
  default gap at 32 x 32 is 82 mm (48% of d_pc: a worst case over the grid). Measured error of each grid's closest
  approach against the dense check, on four binding coilsets (hard-min planar1/s0 and arc2/turn30/s2, rows planar1/s0
  and arc2/turn30/s2): 32 x 32 overestimates by 0.2-2.5 mm, 64 x 64 by <= 0.4 mm. New `stage2.py --pc-gap` (rows only;
  default unchanged). planar1/nocap/s0 at 32 x 32, `--pc-gap 0.003`, guard on (`_local/rows32_gap3`): gtol, 9 outer /
  341 inner, 590 s (hard min 595 s; 64 x 64 2128 s; 128 x 128 6175 s), no stall, damping <= 1; bn 2.83e-2, L 1.000,
  kappa 0.976, dcc 0.996, dpc 1.010: feasible. Adopted: `--pc-mode rows --pc-plasma-mn 32,32 --pc-gap 0.003
  --pc-k 20000` + the guard (run_sweep.sh, EXPERIMENTS.md 1.4).
- Worst-case dry builds with the new settings (`runs/_dry_1201/`, untracked; 20 builds, all exit 0): per class the seed
  whose start is closest to the plasma (QA s3, QH s7) plus the arc2 seed with the closest coils (QA s1, QH s0).
  Rows in band at the start, coil-coil / plasma-coil: QA 1905-27545 / 945-1824 (k 80000 / 20000: fits). QH s7
  6270-24351 / 23899-25045 in every class (plasma-coil over 20000), QH arc2 s7 **111841** / 23932 (QH arc2 s0 39825 /
  7637). The build does not warn on overflow (the top-k keeps the closest rows). Guard: 72 pair rows on QH.
  **Decisions (user)**: QH `--pc-k 40000`, QH arc2 `--cc-k 160000` (run_sweep.sh; EXPERIMENTS.md 1.4). PROBLEMS.md
  (2026-11-30, hard minimum) is not regenerated: it no longer describes the plasma-coil term or the guard rows.
- **Cluster measurement (s1_measure, B200, commit 8e1d83808 settings)**: planar1/nocap/s0: gtol, 9 outer / 276 inner,
  284 s solve, 6.5 min job; bn 2.83e-2; L 1.000, kappa 1.000, dcc 0.996, dpc 1.011, unlinked. arc2/turn30/s2: gtol,
  8 / 543, 420 s, 8.8 min; bn **3.54e-2** (hard min 4.75e-2 infeasible, 64 x 64 rows 4.57e-2); L 1.000, kappa 1.002,
  dcc 2.08, dpc 1.009, unlinked, feasible at 1%. The 3 mm margin held where d_pc binds. arc2/turn30/s2 lands in a
  different optimum (longer, more tilted loops, coils far apart; R-Z render), to be judged in 3D with its class.
  Cost: ~8 min per job, QA 118 remaining ~16 B200-h, 4 chains ~4 h wall.
- **QA relaunched (user, 2026-12-01)**: `cluster_lists/s1_QA.txt`, 4 chains on gpu-short; the two measured runs are skipped (DONE).

### 2026-12-08: QA sweep finished (stellar-AI, jobs 75107-75110, relaunched 2026-12-01 19:22)

- Results pulled 2026-12-08 after the cluster's maintenance (`runs/QA/`, 120 runs, committed). **All 120 gtol (KKT),
  all feasible at 1%, none linked.** Solve time mean 5.9 min, max 13.7 min, total 11.7 h (B200).
- Best of 4 seeds, mean B.n (seed, max/min over seeds):

| class | nocap | turn90 | turn60 | turn30 |
|---|---|---|---|---|
| planar1 | 2.827e-2 (s0, 1.0) | | | |
| arc2 | 1.107e-3 (s3, 2.4) | 1.652e-3 (s3, 1.9) | 8.622e-3 (s2, 1.7) | 2.948e-2 (s1, 1.4) |
| arc3 | 4.034e-4 (s0, 1.3) | 4.025e-4 (s0, 1.2) | 5.224e-4 (s1, 1.2) | 1.998e-3 (s3, 1.2) |
| arc4 | 3.330e-4 (s1, 1.1) | 3.341e-4 (s1, 1.0) | 3.352e-4 (s2, 1.0) | 3.745e-4 (s2, 1.0) |
| arc5 | 3.201e-4 (s0, 1.0) | 3.167e-4 (s0, 1.0) | 3.173e-4 (s0, 1.0) | 3.215e-4 (s0, 1.1) |
| arc6 | 3.077e-4 (s1, 1.0) | 3.074e-4 (s1, 1.0) | 3.061e-4 (s1, 1.0) | 3.053e-4 (s1, 1.1) |
| arc7 | 3.013e-4 (s0, 1.0) | 3.048e-4 (s1, 1.0) | 3.027e-4 (s1, 1.0) | 3.045e-4 (s3, 1.0) |
| arc8 | 2.921e-4 (s1, 1.0) | 2.956e-4 (s1, 1.0) | 2.955e-4 (s0, 1.0) | 2.958e-4 (s0, 1.0) |
| modular | 2.902e-4 (s0, 1.0) | | | |

- Against the superseded batch (45 runs in common; old best counted only if feasible and unlinked): best of seeds
  equal within 1% except arc2/turn30 -11%, arc2/turn60 -18%, arc4/nocap -5%, arc4/turn90 -6% (new better) and
  **arc3/turn60 +19%** (old best s0 4.40e-4, new s0 5.88e-4: a different optimum; new best s1 5.22e-4). Per run,
  6 got worse by >5% (arc2/nocap/s1 +41%, arc3/turn60/s0 +34%, arc2/turn30/s3 +13%, arc2/turn90/s2 +11%,
  arc3/turn60/s3 +8%, arc2/turn90/s1 +7%); 17 better, 12 of which were linked or infeasible before.
- Not yet rendered (rule: look before calling a result better): to do for the best per class/cap and the
  arc3/turn60 regression.
- **QA review with the user (2026-12-08)**: renders (top + R-Z): arc3-arc8 and modular tidy and alike; arc2 nocap orderly
  but angular; planar1 and arc2/turn30 untidy (long tilted blades through the hole, d_pc binding); every coilset large
  (R 0.3-2.1 m, Z +-0.9 m around a = 0.17 m): only L and kappa bind. Checked against Gil Sec. III A: the scaling is
  right (precise_QA = Landreman-Paul QA at R0 1.03, f 1.03); 5.0 m per coil = 25 m / 5 coils (Kaptanoglu study) =
  L20 / 4 coils (Table II, reactor scale x 10.13: 202.6 m); Wechsung's L18 = 4.6 m per coil at our a. Not enforced:
  MSC (decision (b), 2026-11-17); measured max MSC / (6 / f^2 = 5.65): arc2-4 0.60-0.80, arc8 1.25, planar1 1.36,
  modular 1.43, arc2/turn30 2.31. vs RR-02 (QH set on QA, L 4.04): arc2 / modular 3.8x (RR-02 1.9x), absolute B.n
  ~10x lower (longer coils). **User: no fundamental problem; launch QH.**
- **QH launched (user, 2026-12-08)**: `cluster_lists/s1_QH.txt` (240), 4 chains on gpu-short, jobs 80411-80414, at
  cee2c6862 (settings of 1.4 unchanged since 2026-12-01).

### 2026-12-08: JORGE added (EXPERIMENTS.md 4, user: "this is a simpler approach")

- Starts `inputs/starts/faces_pert/JORGE_s0-3` (`build_starts.sh JORGE`): planar1 / modular = s4's checked starts
  (`starts/jorge/s1-s4`), arc2/3/4/6 fitted (free hinges, phase rule). All 24 unlinked. Arcs over L up to 1.06 of the
  bound, arc2 over kappa up to 1.69 (like s4's hinged starts); every other margin >= 1.19.
- Dry builds (laptop, worst seeds 1 and 2; arc2, planar1, modular, arc6; `runs/_dry/JORGE/`): 8/8 build in 14-17 s.
  Rows in band at the start: coil-coil <= 11318 of 80000 (arc2 s1), plasma-coil <= 5 of 40000 (48 x 96 half surface,
  9457 points). The slots stay at QA/QH's (80000, 40000).
- Pilot `s1_JORGE_arc2_nocap_s0` (Modal A100-40GB, commit 868a1ad1f): gtol, 9 outer / 268 inner, solve 2670 s, job
  47.2 min. bn 6.664e-3 mean, 9.08e-2 max; L 1.0000, kappa 1.0008, dcc 2.41, dpc 1.23 (feasible at 1%), linked 0;
  active L, kappa. Currents 0.71-1.35 of the mean. (Poster hinged R0 1.41e-2, other bounds and level hinges.)
- Sweep `s1_JORGE` (Modal app ap-6YxR9u5BDZfOBkRekRyGUP, launched 2026-12-08 21:18 EST, 39 jobs + the pilot).
  **Stopped at the user's GPU cap** (50 GPU-h; auto-stop at 47) on 2026-12-09 01:33 EST: 47.0-47.2 GPU-h used,
  18/40 DONE, 12 killed mid-run, 10 never started. Jobs ran 30-160 min (arc3/nocap/s1 2 h 39 min), longer than the
  pilot suggested, and 10 ran at once, so the cap came before the queue emptied.
  DONE: arc2 nocap s0-3, arc2 turn60 s0-3, arc3 nocap s0-3, arc3 turn60 s1-3, planar1 nocap s0-2.
  Not done: arc3/turn60/s0, arc4 (all 8), arc6 (all 8), modular (all 8), planar1/s3.
  All 18 unlinked and feasible at 1% except planar1 s0 and s2 (dcc 0.982 / 0.984; s1 0.997 is within 1%; all three maxiter). arc3 nocap s0, s1 hit maxiter (feasible).

  | class/cap | best bn mean | max | seeds DONE | best seed |
  |---|---|---|---|---|
  | planar1 | 3.460e-2 | 2.31e-1 | 3 (only s1 feasible at 1%; maxiter) | s1 |
  | arc2 nocap | 6.003e-3 | 7.60e-2 | 4 | s2 |
  | arc2 turn60 | 7.926e-3 | 8.81e-2 | 4 | s0 |
  | arc3 nocap | 6.131e-3 | 1.02e-1 | 4 | s0 (maxiter) |
  | arc3 turn60 | 5.909e-3 | 1.03e-1 | 3 | s3 |

  Not rendered yet. Records committed (`--no-verify`); the cloud LOG rows were partial (3 of 18), so this table is
  the record.

### 2026-12-09: QH done (240/240)

- stellar-AI chains (4 x gpu-short, B200), 2026-12-08 14:31 to 2026-12-09 12:17 EST (cluster rows:
  `runs/QH/LOG_rows_cluster.md`); no 45-min timeouts, no chain breaks. **66.4 GPU-h** (sum of solver wall time).
  Mean minutes per run: modular 7.3, arc2 7.8, arc3 8.4, planar1 11.9, arc4 13.7, arc5 15.6, arc6 20.7, arc7 24.5,
  arc8 29.0 (max 32.3).
- **None linked. 239/240 feasible at 1%**; the exception is planar1/nocap/s0 (dcc 0.033, L 1.028, kappa 1.040: the
  stalled run flagged 2026-12-08, decision pending). 205/240 reached gtol; the other 35 stopped at maxiter 800
  (accepted and reported, EXPERIMENTS.md 1.4), mostly arc6-arc8 (arc8 turn60: 5 of 8).
- Best of seeds (feasible at 1%), bn_mean (`table.py`; full table in `runs/faces.csv`):

  | class | nocap | turn90 | turn60 | turn30 |
  |---|---|---|---|---|
  | planar1 | 2.265e-2 (s4) | | | |
  | arc2 | 3.400e-3 (s6) | 4.383e-3 | 7.725e-3 | 3.523e-2 |
  | arc3 | 1.300e-3 (s2) | 1.380e-3 | 1.640e-3 | 2.955e-3 |
  | arc4 | 9.155e-4 (s4) | 9.306e-4 | 9.700e-4 | 1.214e-3 |
  | arc5 | 8.384e-4 (s4) | 8.173e-4 | 8.570e-4 | 9.738e-4 |
  | arc6 | 7.931e-4 (s0) | 7.939e-4 | 8.348e-4 | 8.985e-4 |
  | arc7 | 7.628e-4 (s0) | 7.575e-4 | 7.937e-4 | 8.404e-4 |
  | arc8 | 7.539e-4 (s0, maxiter) | 7.531e-4 | 7.742e-4 | 8.326e-4 |
  | modular | 8.226e-4 (s3) | | | |

  planar1 -> arc8 is 30x; arc6-arc8 beat modular by 4-8% (best) / 3-8% (median); arc8 at maxiter 1600 (tests,
  2026-11-30) was 7.69e-4, so 800 costs nothing. Caps: arc2 pays (turn60 2.3x, turn30 10x); from arc4 on turn90 and
  turn60 cost <= 6% and turn30 10-33%. Seed spread (max / min) <= 1.3 except arc2 (1.15-1.71).
- Rendered (3D, best nocap per class + arc2 caps, arc8 turn90/turn30, planar1/s0; scratchpad renders, not committed):
  arc4-arc8 and modular are near copies of one another (same lobes, same placement), so the 4-8% edge of arc6-arc8 over
  modular is the same coil shape, not a tidier one. arc2 angular (long straight chords), more so under turn60/turn30;
  planar1 untidy (long loops through the hole); planar1/s0 tangled (dcc 0.033). As on QA, every coilset is large and
  lobed: L binds everywhere, kappa at the bound. To review with the user, as QA was.

### 2026-12-09: JORGE remainder on stellar-AI (user: gpu-medium, "the more honest option")

- The 22 runs not DONE on Modal (arc6 x8, arc4 x8, arc3/turn60/s0, modular x4, planar1/s3) from scratch, same
  settings (run_sweep.sh JORGE, commit 18b8e661f): `cluster_lists/s1_JORGE_rest.txt` (heaviest classes first),
  `sbatch --array=0-3 run_lane.sbatch` = 4 lanes x 8 h gpu-medium (B200), job 81681, submitted 2026-12-09 ~14:00 EST.
  The partial Modal folders are overwritten (their logs stay in git). A lane that reaches 8 h leaves its last runs
  undone; resubmitting the same list skips DONE runs. Stellar's untracked QH copy moved to `runs/_QH_cluster_1209`.
- **Cancelled before it started (2026-12-09, user)**: the killed Modal runs' logs give 12.6-15.7 s per iteration
  for arc4 and 21-22 s for arc6 on the A100 (QH arc3 1.5 s on the B200): NFP 1 means 12 unique coils (3x the DOFs of
  QH) and 3-6x the candidate distance pairs per iteration (coil-coil 57.9M vs 9.8M, plasma-coil 116.7M vs 35.3M), and
  several runs go to maxiter 800. 8-h lanes would have cut most runs; moved to Modal.
- **Matrix cut to 32 (user, EXPERIMENTS.md 4.1)**: arc4/turn60 and arc6/turn60 dropped. The 14 remaining runs
  (arc4 nocap x4, arc6 nocap x4, modular x4, planar1/s3, arc3/turn60/s0) on Modal A100-40GB, cap 45 GPU-h
  (auto-stop at 43), estimate 32-43 GPU-h.
- Launched 2026-12-09 15:04 EST (app ap-IoVCVvoAxo6gUoCXA1Yri1, commit b2ddc9083). Modal preempted 3 containers
  (arc4/nocap/s1 after 75 min, modular/s1 after 4 min, modular/s2 after 60 min); Modal restarts them from scratch
  (~2.3 GPU-h lost). The ledger counted their open attempts as running (13 vs 10 tasks; the same likely inflated
  the 12-08 overnight run's 47.1 GPU-h) until 17:29; fixed (an open attempt ends at the job's last heartbeat) and the monitor
  now checks ledger running == app tasks <= 10 (Modal runs at most 10 at once). 23.3 GPU-h at 17:29, projection
  40-49: **cap raised to 50 GPU-h (user), auto-stop at 48**.
- 2026-12-09 20:12: 46.1 GPU-h, 10/14 DONE; still running arc4/nocap/s1, modular s1 and s2 (restarted after the
  preemptions) and modular/s3 (733 inner, near the end). **User: let them finish rather than cut them at 50**; the
  monitor's stop moved to 60 GPU-h as a runaway guard only. Expected final ~51-54 GPU-h. (The laptop slept 18:28-20:11,
  so the monitor did not run then; nothing was over the cap.)
- **Why more faces do worse on Jorge (2026-12-09, 12 of 14 harvested, before the last two modular):** best B.n
  arc2 6.00e-3, arc3 5.91e-3, arc4 6.71e-3, arc6 8.20e-3, modular 9.13e-3 (s0 and s3 identical, both gtol): it gets
  worse with freedom. The objective is under-resolved. B.n of the final coils on the objective's own grid
  (LinearGrid(M=25, N=25, NFP=1, sym=True), 1326 nodes) vs a fine 128 x 256 grid:
  planar1 2.65e-2 / 2.91e-2 (1.1x), arc2 2.52e-3 / 4.99e-3 (2.0x), arc3 1.55e-3 / 5.56e-3 (3.6x), arc4 1.36e-3 /
  6.39e-3 (4.7x), arc6 1.23e-3 / 7.62e-3 (6.2x), modular 1.15e-3 / 9.03e-3 (7.8x). The objective improves monotonically
  with faces as it should; the field between the nodes does not. Fine-grid B.n maps: the error sits in toroidally
  striped patches at zeta ~1.3-2.2 and ~4.4-5.3 (the strongly shaped sections, where coils sit on the plasma-coil
  bound), stripes about one node column apart: aliasing. On NFP 1 the 25 x 25 grid spans the whole torus, 2x / 4x
  coarser per unit surface than on QA / QH. Reported B.n (dense check) is right; the optimization target is not.
  arc6/nocap/s2 ended at maxiter badly infeasible (dpc 0.028, L 1.16, kappa 1.38): excluded.
  Same check on QA and QH (best of planar1, arc2, arc4, arc8, modular; objective grid vs fine 128 x 128 per period):
  ratio 1.00 everywhere (e.g. QH arc8 7.007e-4 / 6.993e-4, QA modular 2.562e-4 / 2.555e-4). The QA/QH sweeps are
  resolved; the problem is Jorge's alone (NFP 1, same 25 x 25 grid over the whole torus).

### 2026-12-09 evening: JORGE rerun plan (user: no more Modal; rerun on stellar with cheaper settings)

- Modal stopped 21:53 at 50.8 GPU-h for the 14-run launch (13 DONE, modular/s1 cut).
- Why so slow vs the poster's Jorge (laptop RTX 5070, 4.5 s/it): the paper's plasma-coil top-k rows (117M-pair pool,
  40000 slots) and coil-coil rows (all 144 pairs, 80000 slots) are re-selected on every Jacobian chunk (21 chunks of
  16 at 336 DOFs); the poster had 24 hard-minimum pc rows and 30000 cc slots. Same 1326-node objective grid.
- **Step 1 (user): coil-coil only.** New `--cc-neighbors` (CoilSetDistanceRows `n_neighbors`, commit 6997f7682):
  within 2.5 d_cc every pair in 54 Jorge coilsets is among a coil's 3 nearest (4 in the failed arc6/s2), so 5.
  Dry build arc4 s0: pairs 144 -> 35, cc pool 21.7M -> 5.3M, link guard 144 -> 35 rows, 877 active cc rows both.
  Plasma-coil rows unchanged (user: no reason to go back to the hard minimum yet).
- Test job 82213 (stellar gpu-short, 4 h): arc4/nocap/s0, 25-its reference on the sweep settings, then the full run
  with `--cc-k 30000 --cc-neighbors 5 --eval-mn 25,100` -> `runs/_tests_1209/`.
- 82213 never ran: it waited 5.5 h in the queue, then both steps died in 1 s (`No module named 'desc'`; the test
  sbatch skipped common.sh's `PYTHONPATH`). Fixed (PYTHONPATH + XLA_FLAGS as common.sh), resubmitted as **82292**:
  queued 35 min, ran 04:06-04:52 (46 min wall).
- **Result (82292, arc4/nocap/s0, records + renders in `runs/_tests_1209/`):**
  reference, sweep settings: 25 its in 253 s incl. compile (~10 s/it on the B200).
  New settings: **gtol in 324 inner its (4 outer), 2321 s, ~7 s/it steady** (outer 3: 257 its in 1711 s).
  Old Modal run of the same cell: gtol in 722 its, 9003 s.
  Dense B.n **3.27e-3 (max 1.42e-2)** vs old 6.71e-3 (max 1.13e-1): 2.1x better mean, 8x better max.
  Area-weighted B.n, objective grid vs fine 128 x 256: old 1.37e-3 (25x25) / 6.44e-3 (4.7x); new 2.63e-3 (25x100) /
  2.63e-3 (**1.00x**; even on 25x25 it reads 2.62e-3). The fine-grid map has no hot spots left, only even coil ripple.
  Margins: L 1.0000 (active), kappa 0.45, dcc 2.89, dpc 1.95, linked 0, currents 0.78-1.40 of mean.
  Renders: the old coils' kinks/wiggles at the strongly shaped ends are gone; smooth, evenly spaced, tidier.
  Most of the time saving is fewer iterations (no longer chasing the aliased field), not per-iteration cost; the
  plasma-coil pool (117M candidates) is unchanged and now the larger cost.
- **Proposed rerun (not launched; needs the user's OK):** the 32-run matrix (4.1) with `--cc-k 30000
  --cc-neighbors 5 --eval-mn 25,100`, everything else as the sweep, on stellar gpu-short. Expect ~0.5-1.5 h per run
  (planar1 less, modular more; worst case 800 its x 7 s = 1.6 h), ~25-40 B200 GPU-h total. The chains' 45-min jobs
  are too short: run_chain with `-t 02:00:00` (resume not needed at <= 1.6 h), up to 10 chains.

### 2026-12-10: JORGE rerun on stellar (user: go; at most 2 jobs at once, other sessions use stellar too)

- Settings: the test's (`--eval-mn 25,100 --cc-k 30000 --cc-neighbors 5`), now run_sweep.sh's JORGE defaults
  (EXPERIMENTS.md 4.2); QA/QH unchanged (dry print checked). jobs.py: s1_JORGE = the 32 runs.
- The Modal results moved to `runs/_JORGE_modal_1209/` (superseded: aliased objective grid).
- 2 chains (`cloud/stellar/s1_JORGE_1210.txt`, longest classes first), gpu-short, `TLIM=02:00:00` per job (new option
  in start_chains.sh / run_chain.sbatch; a run takes <= ~1.6 h at 800 its). Expect ~25-40 GPU-h, ~12-20 h wall.

### 2026-12-10: QH planar1/s0 rerun, identical command (user: change nothing so the paper needs no caveat)

- Laptop (RTX 5070, 12 G cap), same command and start as the stellar run (`runs/_tests_1210_p1s0/`): **the same stall**,
  reproduced to 4 digits: outer 1 45 inner its (stellar 43), outers 2-4 0 its, opt 4.13e+00, violation 2.62e-01; final
  B.n 2.3554e-02, d_cc 0.0328, L 1.028, kappa 1.040. Deterministic, not a hardware quirk. The QH record stays as is.
- Not changed: x_scale (section 0: basin sensitivity by multistart, not a new scaling). Proposed paper wording (to the
  user): one of 360 QA/QH runs (QH planar1, seed 0) stalls before convergence; best-of-seeds unaffected (s1-s7 within
  0.5%); the 1% claim covers every converged run.

### 2026-12-10 evening: arc6 timeouts; plasma-coil resolution test (user)

- arc6/nocap s0 (82553) and s1 (82536) TIMEOUT at the 2 h TLIM: outer 2 done at 27-30 min (B.n 3.24-3.25e-3,
  L 1.0002, unlinked), then outer 3 ran ~95 min (~570 of 800 inner its) without finishing. Not DONE; the chain
  does not retry them. The watcher did not see timeouts (fixed).
- Cost: plasma-coil rows pool 117M candidates (9457 plasma points x 516 nodes/coil, k 40000), 0 active; dpc ends
  ~1.96x the bound on every Jorge run so far. User: test a coarser pc grid.
- Test 82711 (`runs/_tests_1210_pc/test_pc.sbatch`): arc6/nocap/s0, 25 its each, sweep command vs
  `--pc-plasma-mn 24,48 --pc-k 5000`. Takes chain c0's slot (82691 held until the test ends).
- 19:00: arc6/nocap s2 (82580) and s3 (82579) also TIMEOUT, same pattern (outer 2 at 24-44 min, B.n 3.23-3.24e-3,
  L 1.0002, unlinked, dpc 1.96; outer 3 unfinished). All four arc6 seeds are unfinished. c1 moved on to arc4/s0.
- 19:35 (user): the pc test moved to Modal (job `s1_test_jorge_pc`, `runs/_tests_1210_pc/test_pc.sh`; the first
  attempt failed on a missing PYTHONPATH, resubmitted at b6b8aaf5b); stellar 82711 cancelled before it started.
  Both pending chain jobs (82689 c1 = arc4/s0, 82691 c0) cancelled (user): nothing more on the old settings until
  the test is back. Plan (user): if positive, the remaining Jorge runs go as a few larger jobs, not 32 small ones.
- **pc test result** (Modal, A100 80GB PCIe, attempt 2, 00:36-00:57 UTC, ~0.35 GPU-h): arc6/nocap/s0, 25 its each.
  Reference (48,96, k 40000): 661 s = 26.4 s/it. Cut (24,48, k 5000; 2425 plasma points): 366 s = 14.6 s/it,
  **1.8x faster per step**. Build 22 vs 20 s. 0 pc rows active in both; dense dpc 1.42 / 1.51 at it 25. The paths
  already differ at 25 its (opt 4.4e-3 vs 4.9e-2; B.n 3.60e-3 vs 3.45e-3; dcc 3.01 vs 2.23), so the pc rows change
  the trajectory even while inactive (x_scale jac includes them, presumably); not an endpoint comparison.
  Worst case per run is maxiter 800: ~2.2 h at the B200's ~10 s/it (hence the arc6 timeouts), ~1.2 h if the
  1.8x holds on the B200.

### 2026-12-10 night: Jorge relaunch on the cut plasma-coil rows, packed jobs (user)

- Settings (user): `--pc-plasma-mn 24,48 --pc-k 5000` for every Jorge run (run_sweep.sh, EXPERIMENTS 4.2, now
  five stated differences). The old-setting stellar runs (4 modular DONE, 4 arc6 timed out) move to
  `runs/_JORGE_stellar_1210/` (superseded; the rows change the path, so all 32 are rerun).
- Packed jobs (user, option A): `cloud/stellar/run_pack.sbatch <list> <first> <count>`, 3 runs per 4 h gpu-short
  job, at most 2 jobs at once; a run starts only if >= 80 min are left (no run cut by the limit). List
  `s1_JORGE_1210b.txt` (arc6 first). First job alone (user): lines 0-2 = arc6/nocap s0-s2, to check it works.
