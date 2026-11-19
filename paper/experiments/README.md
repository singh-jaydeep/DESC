# Paper experiments

One folder per section of `paper/EXPERIMENTS.md` (the spec; it governs every setting). Each folder holds its
numbered drivers, `README.md` (what, status, the steps in order, where every output lands), `LOG.md` (every launch,
appended automatically, plus the notes on what was chosen and why), `runs/` (outputs; text tracked in git, `.h5` and
`.npy` not) and `findings.md` (the result, written when the section is done).

| folder | section | status | blocking |
|---|---|---|---|
| `s2_designs/` | 2. QA designs B and F, one pipeline (near axis -> fb12 -> single stage -> polish -> fb14 -> metrics) | ready: step 1; steps 3-4 dry-built on the poster's F | step 3 on Modal (`cloud/`) |
| `s3_compare_F/` | 3. planar vs hinged vs free on design F | set up; starts prototyped on the poster's F | s2's F60 equilibrium |
| `s4_jorge/` | 4. Jorge 2022 QI: hinged ladder -> C, planar and free controls | set up; 32 dry builds clean | perturbed seeds; bounds-by-eye renders |
| `s1_faces/` | 1. faces sweep, precise_QA and precise_QH, 360 runs | set up; perturbed seeds built | Modal (`cloud/`, ~70 A100-h) |

Run order (EXPERIMENTS.md): s2 -> s3 and s4 -> s1 -> optional O1.

## Shared pieces

| file | what |
|---|---|
| `common.sh` | sourced by every driver: paths, env, and the helpers `run_step` (memory cap, `launch.txt`, `stdout.log`, `DONE`, a `LOG.md` row), `check_result` (converged / linked / crashed), `make_start` and `render` (the poster's `make_start.py` and `view.py`, as the spec says starts are built), `flatten`, `manifest_add` |
| `arm_summary.py` | best-of-seeds per arm with the spread and the recovery ratio R (s3, s4) |
| `score_coils.py` | the one coil scoring function (dense check + B.n metric (i)); every start's `score_<class>.json` and every faces run |
| `perturb_coils.py` | the seeds: in-plane low-mode perturbations of a start's planar coils (section 0 seeds row) |
| `z0_hinges.py` | hinge parameters at each coil's z = 0 crossings (two-face arcs with both hinges on the joint plane) |
| `plot_starts.py` | small-multiples figure of starts (`<section>/starts_figs/`); look before launching |
| `problems.py` | `<section>/PROBLEMS.md` from the dry builds (`DRY=1 bash <driver>`): every run's problem as built |
| `cloud/` | Modal: the same drivers on A100s, outputs on a Volume, harvested back into `runs/` (`cloud/README.md`) |

Shared tools stay in `paper/`: `stage2.py`, `single_stage.py`, `free_boundary.py`, `trace_lines.py`, `near_axis/`,
`metrics/`, `lib/` (`dense_check.py`, `flatten_coils.py`, ...), `inputs/` (starts, bounds, states, MANIFEST).
`paper/runs/` holds only the port's acceptance runs (8a).

## Conventions

- Run any driver from anywhere: `bash paper/experiments/s2_designs/1_near_axis.sh B`.
- Every driver starts with a header that states its problem exactly (objective, constraints, grids, solver), its
  inputs and its outputs, with the EXPERIMENTS.md subsection it implements.
- A finished step (`DONE`) is skipped on a rerun; delete `DONE` to redo it. The old outputs are overwritten, so move
  a folder aside first if it should be kept.
- Before launching a section: `DRY=1 bash <driver>` (build-only), `python paper/experiments/problems.py <section>`,
  read `PROBLEMS.md` and `starts_figs/`.
- Settings are confirmed with the user before a launch (memory: confirm run configs before launching); any deviation
  from the spec is written in `LOG.md` with its reason.
