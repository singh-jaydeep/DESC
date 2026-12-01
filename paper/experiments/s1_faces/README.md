# s1_faces: field error vs number of planar faces (precise_QA, precise_QH)

Spec: `paper/experiments/EXPERIMENTS.md` section 1 (it governs). Status: **set up; new starts built 2026-11-19 (LOG.md)**. Runs last of the four
(largest compute).

## Files

| file | what |
|---|---|
| `build_starts.sh` | the seeds: base circles + in-plane 0.5 a perturbations, every class fitted per seed, into `inputs/starts/faces_pert/` |
| `starts_figs/` | figures of the starts (`../tools/plot_starts.py`); look before launching |
| `run_sweep.sh` | the sweep: stage 2 then `code/score_coils.py` per run; `CLASSES=`, `CAPS=`, `SEEDS=` restrict it |
| `code/score_coils.py` | the one scoring function (shared): dense check against `faces_precise_<CFG>.json`, B.n metric (i) on 96 x 72, `fold_deg_max`, `corner_deg`, dof per coil |
| `table.py` | `runs/faces.csv` (one row per run) and the per-(class, cap) markdown summary |
| `LOG.md` | every launch and every decision taken while running |
| `findings.md` | (to write) the result: table + figure notes |

## Design matrix (1.8) and seeds (1.3)

| config | arcs (arc2..arc8) | planar1, modular | runs |
|---|---|---|---|
| QA, `faces_precise_QA.json`, maxiter 800 | seeds 0-3 x caps {none, 90, 60, 30} | seeds 0-3, no cap | 7x4x4 + 2x4 = 120 |
| QH, `faces_precise_QH.json`, maxiter 800 (was 1600; 2026-11-30) | seeds 0-7 x the same caps | seeds 0-7 | 7x8x4 + 2x8 = 240 |

Solver (EXPERIMENTS.md 1.4): plasma-coil top-k rows (32 x 32, 3 mm margin; k 20000 QA, 40000 QH; QH arc2 cc-k
160000) and the link guard, both **since 2026-12-01 (user)**
after the first QA batch stalled (hard minimum) and linked (first inner step); LOG.md 2026-12-01. That batch is
superseded.

Seeds (perturbed shapes, decided 2026-11-19): s0 = the base circles (QA r/a 3.2, QH 2.5); k >= 1 = those circles with
an in-plane low-mode shape change of 0.5 a (seed k); every class of a seed is fitted from its planar1, arcs with the
seed's hinge rotation (QA 0, 1/4, 1/2, 3/4; QH also 1/8, 3/8, 5/8, 7/8). `seed.json` and `score_<class>.json` in
each seed folder. Starts need only be unlinked; the AL starts from infeasible points (record it per run).

## Where things are

```
inputs/starts/faces_pert/<CFG>_s<k>/<class>.h5   the starts (build_starts.sh; seed.json, score_<class>.json)
runs/<CFG>/<class>/<cap>/s<seed>/             cap = nocap | turn90 | turn60 | turn30
    launch.txt  stdout.log  DONE              (common.sh)
    cmd.txt run.log outer.json result.json result.h5   (stage2.py)
    score.json  score.log                     (score_coils.py)
runs/faces.csv                                (table.py)
```

## To-dos before launch

- Compute: 360 runs, ~70 A100-h at RR-02's rate. **The stellar-AI cluster first, Modal if its queue is too long**
  (user, 2026-11-30). Modal: `../cloud/`, groups `s1_QA` (120 jobs) and `s1_QH` (240), one container per run, then
  `python paper/experiments/cloud/harvest.py s1_faces`. The cluster: one array task per run (see HANDOFF.md).
  `run_sweep.sh` also runs locally, one job at a time.
- Seeds: built (QA 4, QH 8 per class) and plotted (`starts_figs/`); dry builds clean (`PROBLEMS.md`).
- Figure layout: deferred (user).
