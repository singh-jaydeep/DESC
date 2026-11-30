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

## Board

Updated 2026-11-30. Run order (EXPERIMENTS.md): s2 -> s3 and s4 -> s1 -> optional O1.

| section | status | done | next action | blocked on |
|---|---|---|---|---|
| `s2_designs/` (designs B, F) | **step 3 accepted; step 4 next** | steps 1-3 for B and F (2026-11-20 .. 30); gate: B narrow pass, F failed (2/5), F rerun from shell 4; step 3: F's 2/5 islands gone, both nested past the edge; renders `runs/renders/` (`render.sh step3`) | **step 4 polish** (`4_polish.sh B`, `4_polish.sh F from_k4`), then 5-6. Measure how much of the B.n gap to the poster (11x B, 27x F after step 3; tighter L and d_cc active) the polish recovers | - |
| `s3_compare_F/` (planar / hinged / free on F) | set up | drivers; starts prototyped on the poster's F: hinges at the z = 0 crossings (`LOG.md`); trace offsets decided | after s2's F60: `build_starts.sh`, `DRY=1 run.sh`, launch | s2 (F60's final equilibrium) |
| `s4_jorge/` (Jorge QI) | **ready to run** | drivers; perturbed seeds s1-s4 (`starts_figs/`); 32/32 dry builds on the new seeds clean, all unlinked, cc slots <= 10,836 of 30,000 (`PROBLEMS.md`); eval grid 25 x 25 kept; **starts confirmed by eye 2026-11-30 (user)** | the ladder (`1_ladder.sh`), then `render.sh R0` and show the user (second by-eye check) | - (heavier compute: next agent) |
| `s1_faces/` (faces sweep) | seeds built | perturbed seeds (`starts_figs/`), QA dry builds 64/64 (`PROBLEMS.md`); watch QH s4/s7 (d_pc 0.51/0.37 at the start) | QH dry builds (queued 2026-11-20 after s4's); then `s1_QA` (120 jobs) on Modal | the user's go (~70 A100-h in all) |
| `cloud/` (Modal) | **works** (note: `--detach` with several jobs works; both s2_gate containers ran) | app, jobs, harvest; `smoke_dry` passed on Modal 2026-11-20 (A100-40GB, 1.5 min; start check identical to the laptop's; harvest verified) | ready for real jobs | - |

Open questions for the user: none outstanding (2026-11-20).

## Recent decisions (details in EXPERIMENTS.md and the LOGs)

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
