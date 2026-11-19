# s1_faces: field error vs number of planar faces (precise_QA, precise_QH)

Spec: `paper/EXPERIMENTS.md` section 1 (it governs). Status: **set up; new starts built 2026-11-19 (LOG.md)**. Runs last of the four
(largest compute).

## Files

| file | what |
|---|---|
| `build_starts.sh` | the 6 new planar1 + modular starts (QA s8 at r/a 3.35; QH s10-s14), into `inputs/starts/faces/` |
| `run_sweep.sh` | the sweep: stage 2 then `score.py` per run; `CLASSES=`, `CAPS=`, `SEEDS=` restrict it |
| `score.py` | the one scoring function: dense check against `faces_precise_<CFG>.json`, B.n metric (i) on 96 x 72, `fold_deg_max`, `corner_deg`, dof per coil |
| `table.py` | `runs/faces.csv` (one row per run) and the per-(class, cap) markdown summary |
| `LOG.md` | every launch and every decision taken while running |
| `findings.md` | (to write) the result: table + figure notes |

## Design matrix (1.8) and seeds (1.3)

| config | arcs (arc2..arc8) | planar1, modular | runs |
|---|---|---|---|
| QA, `faces_precise_QA.json`, maxiter 800 | seeds 0 5 6 7 (r/a 3.2, hinge rotations) x caps {none, 90, 60, 30} | seeds 0 4 3 8 (r/a 3.2, 3.25, 3.3, 3.35), no cap | 7x4x4 + 2x4 = 120 |
| QH, `faces_precise_QH.json`, maxiter 1600 | seeds 0 3..9 (r/a 2.5, rotations) x the same caps | seeds 0 1 2 10..14 (r/a 2.5, 2.4, 2.6, 2.3, 2.35, 2.45, 2.55, 2.7) | 7x8x4 + 2x8 = 240 |

Known at the start: QA arc2 starts are d_pc-infeasible (0.93) and arc2 starts 1.7 deg over the 30 deg cap; the AL
starts from infeasible points there (record it per run).

## Where things are

```
inputs/starts/faces/<CFG>_s<k>/<class>.h5     the starts (existing + build_starts.sh's)
runs/<CFG>/<class>/<cap>/s<seed>/             cap = nocap | turn90 | turn60 | turn30
    launch.txt  stdout.log  DONE              (common.sh)
    cmd.txt run.log outer.json result.json result.h5   (stage2.py)
    score.json  score.log                     (score.py)
runs/faces.csv                                (table.py)
```

## To-dos before launch

- Compute: 360 runs, ~70 A100-h at RR-02's rate. Modal or a cluster is not decided, and there is no submit wrapper
  on this branch yet. `run_sweep.sh` runs locally, one job at a time.
- ~~Build the 6 new starts~~ done 2026-11-19: all unlinked, QA s8 feasible (LOG.md).
- Figure layout: deferred (user).
