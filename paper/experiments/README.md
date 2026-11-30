# Paper experiments: status board (start here)

This file is **the common reference point** for the production experiments: what is done, what is next, what is
blocked, and where everything lives. Every agent (and the user) reads it first and updates it in the same commit as
the work it describes.

## How to work here

| what | where | when to update |
|---|---|---|
| status, next action, blockers | **this file**, the board below | whenever a step finishes, starts, fails, or gets blocked |
| settings and decisions (the spec) | `paper/EXPERIMENTS.md` (one section per experiment; section 0 = conventions for all) | when the user decides something: write it there, marked "decided YYYY-MM-DD (user)"; drivers follow the spec, never the other way round |
| journal of a section | `<section>/LOG.md`: one row per launch (automatic), plus hand notes: what was looked at, what was chosen, why | after every launch you look at, every choice you make |
| results of a section | `<section>/findings.md` (summary tables, figures, the trade-offs taken) | when a result is accepted |
| what each run optimizes, exactly | `<section>/PROBLEMS.md`, generated (`DRY=1 bash <driver>`, then `python paper/experiments/problems.py <section>`) | regenerate when a driver or its starts change |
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
| `s2_designs/` (designs B, F) | **step 3 running on Modal (B base, F from_k4)** | drivers 1-6, 2b (gate trace), 2c (final repair + re-score); decided: bounds `gil_qa_a0p12.json`, first-order near axis first, single stage `--pc-gap 0.002`; steps 1-2 for B and F; **gate 2026-11-30** (`LOG.md`): B passes narrowly (nested to 93%, edge iota 0.22, A 7.70); F fails (coil field breaks at iota 2/5, no surfaces past ~0.07 m; free boundary diverged after shell 4); user chose single stage from F's shell 4 before any second-order fallback | harvest `s2_ss_B`, `s2_ss_F_k4` (submitted 2026-11-30 14:58 EST); **re-trace the F coils** (`2b_gate_trace.sh` on the step-3 coils): if 2/5 islands or edge loss remain, ORDER=2 (`1_near_axis.sh`) | the step-3 jobs |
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
- 2026-11-20: near-axis expansion stays a start only (DESC's `from_near_axis`, no near-axis constraints): the plasma
  is the coils' free-boundary surface.

## Layout

One folder per section of `paper/EXPERIMENTS.md`: numbered drivers, `README.md`, `LOG.md`, `PROBLEMS.md`,
`starts_figs/`, `runs/` (outputs; text tracked in git, `.h5`/`.npy` and `runs/_dry/` not), `findings.md`.

| file | what |
|---|---|
| `common.sh` | sourced by every driver: paths, env, `run_step` (memory cap, `launch.txt`, `stdout.log`, `DONE`, a `LOG.md` row), `check_result`, `make_start`/`render` (the poster's `make_start.py`/`view.py`), `flatten`, `manifest_add`, `perturb_planar`, `minor_radius`; `DRY=1` (build-only) and the cloud hooks |
| `arm_summary.py` | best-of-seeds per arm with the spread and the recovery ratio R (s3, s4) |
| `score_coils.py` | the one coil scoring function (dense check + B.n metric (i)); every start's `score_<class>.json` and every faces run |
| `perturb_coils.py` | the seeds: in-plane low-mode perturbations of a start's planar coils (EXPERIMENTS.md section 0, seeds row) |
| `z0_hinges.py` | hinge parameters at each coil's z = 0 crossings (two-face arcs with both hinges on the joint plane) |
| `plot_starts.py` | small-multiples figure of starts (`<section>/starts_figs/`); look before launching |
| `problems.py` | `<section>/PROBLEMS.md` from the dry builds |
| `cloud/` | Modal: the same drivers on A100s, outputs on a Volume, harvested back into `runs/` (`cloud/README.md`) |

Shared tools stay in `paper/`: `stage2.py`, `single_stage.py`, `free_boundary.py`, `trace_lines.py`, `near_axis/`,
`metrics/`, `lib/` (`dense_check.py`, `flatten_coils.py`, ...), `inputs/` (starts, bounds, states, MANIFEST).
`paper/runs/` holds only the port's acceptance runs (8a).

## Conventions

- Run any driver from anywhere: `bash paper/experiments/s2_designs/1_near_axis.sh B`.
- Before launching a section: `DRY=1 bash <driver>`, `python paper/experiments/problems.py <section>`, read
  `PROBLEMS.md` and `starts_figs/`.
- A finished step (`DONE`) is skipped on a rerun; delete `DONE` to redo it (the old outputs are overwritten, so move
  the folder aside first if it should be kept). Interrupted builders and dry builds resume the same way.
- Every driver's header states its problem exactly (objective, constraints, grids, solver), its inputs and outputs,
  and the EXPERIMENTS.md subsection it implements.
