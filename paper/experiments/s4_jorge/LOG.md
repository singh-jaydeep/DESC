# s4_jorge launch log

Rows are appended by `common.sh`; notes in between by hand.

| start | end | step | exit |
|---|---|---|---|

**2026-11-20, perturbed seeds built** (`build_starts.sh`, `inputs/starts/jorge/s1-s4`; s1 = the poster's r/a 3.6
starts; figure `starts_figs/jorge_seeds.png`). 12 starts, **none linked**. planar / free: L 0.96-1.01, d_cc 1.85-2.26,
d_pc 1.33-1.64 (feasible within ~1%); hinged: L 0.98-1.05, kappa 0.82 (s1) and 1.45-1.61 (s2-s4: the M 5 fit of a
non-circle), d_cc 2.07-2.43, d_pc 1.26-1.47. The earlier dry builds (on the superseded r/a seeds) are in PROBLEMS.md's
cards (unchanged); its start table is regenerated with the new seeds.
- 2026-11-20: dry builds on the new seeds, 32/32 clean (`PROBLEMS.md` regenerated): all starts unlinked; hinged starts
  over L (up to 1.05) and kappa (up to 1.61) as built; cc rows active <= 10,836 of k = 30,000 at the start.

**2026-12-08, replanned (user: "this is a simpler approach. The paper should be compact anyway").** The ladder,
C step and controls of this folder are replaced by the faces sweep on Jorge, run from s1 (`s1_faces/run_sweep.sh
JORGE`, EXPERIMENTS.md 4): planar1, arc2/3/4/6 (caps nocap, 60), modular; 4 seeds (s4's seeds 1-4 = faces seeds
0-3; planar1/modular = s4's planar/free starts). Records in `s1_faces/runs/JORGE/`. What stays here, after the sweep:
level hinges + 2% cap from the best arc2 run, and the edge trace (4.4).
