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
| 2026-11-30 21:59:40 | 22:08:44 | QA/arc4/nocap/s0 | 0 (cloud) |
