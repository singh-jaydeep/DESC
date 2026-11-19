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
