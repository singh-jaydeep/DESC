# Paper experiments: status board (start here)

This file is **the common reference point** for the production experiments: what is done, what is next, what is
blocked, and where everything lives. Every agent (and the user) reads it first and updates it in the same commit as
the work it describes.

## How to work here

| what | where | when to update |
|---|---|---|
| status, next action, blockers | **this file**, the board below | whenever a step finishes, starts, fails, or gets blocked |
| settings and decisions (the spec) | `paper/experiments/EXPERIMENTS.md` (one section per experiment; section 0 = conventions for all) | when the user decides something: write it there, marked "decided YYYY-MM-DD (user)"; drivers follow the spec, never the other way round |
| journal of a section | `<section>/LOG.md`: one row per launch (automatic), plus hand notes: what was looked at, what was chosen, why | after every launch you look at, every choice you make |
| results of a section | `<section>/findings.md` (summary tables, figures, the trade-offs taken) | when a result is accepted |
| what each run optimizes, exactly | `<section>/PROBLEMS.md`, generated (`DRY=1 bash <driver>`, then `python paper/experiments/tools/problems.py <section>`) | regenerate when a driver or its starts change |
| how a section runs | `<section>/README.md` (steps in order, outputs, open points) | when the drivers change |

Rules (from the user; also in memory):
- **Confirm the run settings with the user before every launch**, and ask before stopping a misbehaving run.
- Laptop: one heavy job at a time under the 12 GB cap (`common.sh` does it); WSL dies on a whole-VM OOM.
- Look at every coilset (render it) before calling a result better: intertwined, leaning or crowded = rejected.
- Results are not expected to match the poster's (different bounds and seeds): report major regressions (B.n, QS,
  iota, nested surfaces) to the user before going on.
- Keep it simple: the simplest variant that passes a gate (e.g. first-order near axis), complexity only on evidence.
- Commit the code before a Modal launch (the image ships the working tree; `meta.json` records the commit).
- Commit run records (`runs/`) and `inputs/` with `git commit --no-verify`: the whitespace hooks would edit them;
  code and docs go through the hooks.

## For the agents running an experiment

Each experiment has a `HANDOFF.md` (mission, state, next commands, decisions to bring the user). Read, in order:
this board, your `HANDOFF.md`, your section of `EXPERIMENTS.md`, your `README.md` and `LOG.md`, then your drivers
(their headers and argument lists are the exact problems; `code/` holds the scripts they run).

**Before every launch**: `DRY=1 bash <driver>`, `python paper/experiments/tools/problems.py <experiment>`, read
`PROBLEMS.md`, then show the user the settings and wait for the OK. **While running**: ask before stopping a run;
render and look at every coilset you call a result; report regressions against the poster (B.n, QS, iota, nested
surfaces) before going on. **After**: a `LOG.md` note (what you looked at, what you chose and why), this board's row,
`findings.md` when a result is accepted; commit run records with `git commit --no-verify`, code and docs through the
hooks; push.

**Compute** (user, 2026-11-30): the stellar-AI cluster first, Modal if its queue is too long.
- Cluster: the drivers run as they are. Environment: Python 3.12 with `cloud/requirements.txt` (the laptop's
  desc-env2 pins: jax[cuda12] 0.9.2, numpy 2.4.6, ...) and this repo's DESC (common.sh sets `PYTHONPATH` to the repo).
  No memory cap there (common.sh skips it without systemd-run; `NO_CAP=1` forces it off). One array task per run: the
  command for a job name is `python -c "import sys; sys.path.insert(0, 'paper/experiments/cloud'); import jobs;
  print(jobs.JOBS['NAME']['cmd'])"` (names and groups: `cloud/jobs.py`). Finished steps (`DONE`) are skipped, so
  resubmitting is safe. Bring run records back to this checkout (commit and push from the cluster, or rsync `runs/`).
- Modal: `cloud/README.md` (`modal run --detach paper/experiments/cloud/app.py --jobs <group>`, then
  `cloud/harvest.py <experiment>`); commit first (the image ships the working tree).
- Laptop: one heavy job at a time under the 12 GB cap (8 GB GPU); fine for traces, renders and single stage-2 runs.

## Board

Updated 2026-12-08. Dependencies: s3 needs s2's F60 (step 5); s1 and s4 depend on nothing and can run in parallel with
s2 on the cluster or Modal (EXPERIMENTS.md's order s2 -> s3, s4 -> s1 was the laptop's one-job-at-a-time order).

| section | status | done | next action | blocked on |
|---|---|---|---|---|
| `s2_designs/` (designs B, F) | **DONE: designs accepted (user, 2026-12-08); `findings.md` written** | steps 1-6; final: B A 7.82, iota 0.244/0.215, QS L2 0.44-1.30%; F60 A 7.60, iota 0.382/0.349, QS L2 0.64-1.96%; nested, no island candidates; QS 1.4-2.4x and eps_eff 2-3x worse than the poster (tighter Gil bounds, L/kappa active), B.n equal or better; QS pass declined (user) | none | none |
| `s3_compare_F/` (planar / hinged / free on F) | set up; **unblocked**: F60's step-5 equilibrium accepted (2026-12-08, `s2_designs/runs/F60/5_fb14/eq_fb.h5`); **handoff ready** (`HANDOFF.md`) | drivers; starts prototyped on the poster's F (hinges at the z = 0 crossings); trace offsets decided | `build_starts.sh`, dry builds, launch (HANDOFF.md) | s2 (F60's final equilibrium, step 5) |
| `s4_jorge/` (Jorge QI) | **replanned 2026-12-08 (user): the faces sweep on Jorge** (EXPERIMENTS.md 4) | the old ladder/controls plan is dropped; the sweep runs from s1 (`run_sweep.sh JORGE`, 40 runs: planar1, arc2/3/4/6 x nocap/60, modular; 4 seeds; group `s1_JORGE`); starts `faces_pert/JORGE_s0-3` | Modal results superseded (objective grid too coarse on NFP 1); rerun on stellar running (see s1 row); then level hinges + 2% cap from the best Jorge arc, edge trace | see s1 row |
| `s1_faces/` (faces sweep) | **QA done (120/120, 2026-12-08); QH done (240/240, 2026-12-09, 66.4 GPU-h; LOG 2026-12-09); JORGE: rerun on stellar running (32 runs, 2 chains, from 2026-12-10); Modal results superseded (aliased objective grid)** | settings (user, 2026-12-01): plasma-coil rows (32 x 32, 3 mm margin) + link guard; QH pc-k 40000, QH arc2 cc-k 160000 (EXPERIMENTS.md 1.4). QA: all 120 KKT, feasible, unlinked; 5.9 min mean per run (B200), 11.7 h total; best-of-seeds table in LOG.md 2026-12-08 (B.n 2.8e-2 planar1 -> 2.9e-4 arc8 / modular); vs the superseded batch: equal or better except arc3/turn60 +19% | QH renders to review with the user; QH planar1/s0 closed (deterministic AL stall, reported as is; wording in findings.md); JORGE rerun (32 runs) on stellar with `--cc-k 30000 --cc-neighbors 5 --eval-mn 25,100`: monitor, harvest, best-of-seeds table + renders (test 82292 arc4/s0: B.n 3.27e-3 vs 6.71e-3, grid ratio 1.00; LOG 2026-12-10); no more Modal | the user: QH review |
| `cloud/` (Modal) | **works** (note: `--detach` with several jobs works; both s2_gate containers ran) | app, jobs, harvest; `smoke_dry` passed on Modal 2026-11-20 (A100-40GB, 1.5 min; start check identical to the laptop's; harvest verified) | ready for real jobs | - |

Open questions for the user (2026-11-30): none outstanding; the next ones come from s2 step 4 (B.n gap) and s4's R0 renders.

## Recent decisions (details in EXPERIMENTS.md and the LOGs)

- 2026-11-30: **bounds rounded to nice values** (nearest 2 significant figures; QA files keep d_pc = 2 d_cc; all changes
  within 3.1%; table in `inputs/README.md`). Every `PROBLEMS.md` predates this: redo the dry builds before confirming.

- 2026-11-19: bounds per configuration (Gil QA set on QA plasmas, QH set on QH and Jorge); `gil_qa_a0p12.json`
  confirmed for B, F and s3.
- 2026-11-19: seeds = perturbed shapes (base circle + in-plane low-mode perturbations of 0.5 a), every experiment.
- 2026-11-19: single stage `--pc-gap 0.002`; Jorge objective grid 25 x 25; s3 trace offsets 0.01-0.15 m; Modal for
  the faces sweep and the single stage.
- 2026-11-19: near axis first order first; the second-order states are the fallback (gate after step 2).
- 2026-11-30: **compute: try the stellar-AI cluster first, Modal if its queue is too long** (user). The agents assess the
  cluster directly; the main concern is the faces sweep's wall time (~70 A100-h, 360 runs). `cloud/` is the Modal path.
- 2026-11-30: s2 step 3 accepted (user: "relatively happy"); open items carried into step 4 (s2 LOG).
- 2026-11-30: paper/experiments/ made self-contained (tools/, inputs/, code/ links, flat drivers), and everything else
  under paper/ removed (user): the spec is now `experiments/EXPERIMENTS.md`, the Gil paper `reference/` (untracked), the
  port's 8a basins finding `s2_designs/background/`; legacy inputs pruned (in git history).
- 2026-11-20: near-axis expansion stays a start only (DESC's `from_near_axis`, no near-axis constraints): the plasma
  is the coils' free-boundary surface.

## Layout (self-contained since 2026-11-30: nothing outside paper/experiments/ is used)

```
paper/experiments/
  README.md            this board
  common.sh            sourced by every driver: paths, run_step (record + memory cap), helpers; its header lists all
  tools/               the ONE real copy of every script a driver runs, as a flat list (tools/README.md);
                       tools/lib/ = the modules they import (dense_check, bdry_repair/, near_axis/, poster helpers)
  EXPERIMENTS.md       the spec (what each experiment runs and why; decisions dated)
  inputs/              starts, bounds, equilibria, near-axis states; pinned in MANIFEST.sha256
  reference/           the Gil et al. paper the bounds come from (untracked)
  cloud/               Modal: the same drivers on A100s, outputs on a Volume, harvested back (cloud/README.md)
  s<N>_<name>/         one per EXPERIMENTS.md section:
    README.md            steps in order, outputs, open points
    <k>_<step>.sh        the drivers: a header (what, how to run, reads, writes, where), the settings, then each
                         tool call as a commented argument list
    code/                LINKS into tools/: exactly the scripts this experiment's drivers run (open them here)
    LOG.md, PROBLEMS.md, findings.md, starts_figs/
    runs/                outputs (text tracked in git; .h5/.npy/.npz and runs/_dry/ not)
```

`python paper/experiments/tools/check_code.py` checks that every experiment's `code/` matches what its drivers call
(`--fix` remakes the links). Edit tools in `tools/` (or through a `code/` link: same file); never copy them.

## Conventions

- Run any driver from anywhere: `bash paper/experiments/s2_designs/1_near_axis.sh B`.
- Before launching a section: `DRY=1 bash <driver>`, `python paper/experiments/tools/problems.py <section>`, read
  `PROBLEMS.md` and `starts_figs/`.
- A finished step (`DONE`) is skipped on a rerun; delete `DONE` to redo it (the old outputs are overwritten, so move
  the folder aside first if it should be kept). Interrupted builders and dry builds resume the same way.
- Every driver's header states what it does, how to run it, what it reads and writes, and where it runs; the problem
  itself (objective, constraints, grids, solver) is the commented argument list below the settings.
