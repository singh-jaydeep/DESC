# Production experiments of the piecewise-planar coil paper

**Status of every experiment: `experiments/README.md` (the board).** This file is the spec: settings and decisions.

One section per experiment, all in the same fields, so that (a) the paper's methods text can be written from the
**Problem** and **Solver** fields and (b) the experiment agent can run each section as written. Sections are
discussed with the user before they are marked READY; nothing is launched from a section that is not READY.

Prior results (poster era, `js/qa-poster`) are references, not targets: the production runs use the ported code on
this branch, and a different B.n can be a different basin (`s2_designs/background/8a_basins.md`).

## 0. Method conventions (apply to every experiment unless its section says otherwise)

Decided with the user 2026-11-17.

| topic | convention |
|---|---|
| solver | `lsq-auglag-composite` (`stage2.py`): slack-free AL, every engineering bound a hard constraint; gtol 1e-6, ctol 1e-6, ftol = xtol = 0; `--maxiter` counts inner (subproblem) iterations in total. AL defaults (not changed anywhere): initial penalty mu = 10 on every row, multipliers 0; tolerance schedule of Conn-Gould-Toint / Nocedal-Wright alg. 17.4 with omega_0 = min(scaled gradient at x0, 1e-2), eta_0 = min(violation at x0, 1e-2), alpha_omega = beta_omega = 1, alpha_eta = 0.1, beta_eta = 0.9, penalty increase tau = 10; stop after 3 consecutive stalled subproblems (`desc/optimize/aug_lagrangian_composite.py`) |
| objective (stage 2) | DESC `QuadraticFlux`: B.n on the fixed boundary, area-weighted, normalized by B R0 a; weight 1 (the only objective term, so its weight sets no trade-off). Eval grid `LinearGrid(M=25, N=25, NFP, sym=eq.sym)` on rho = 1 (`--eval-mn`). Biot-Savart source: arcs composite Gauss-Legendre 24 nodes per arc; FourierPlanar / FourierXYZ `LinearGrid(N=50)` (`--field-n`). Vacuum: coil field only |
| constraints (stage 2) | per-coil length <= L (composite GL 24 per arc; `LinearGrid(N=400)` for smooth coils); max |kappa| <= kappa (grid row below); sum of coil currents fixed; `--current-band f`: each current within (1 -+ f) x the mean; d_cc, d_pc (rows below); arc options: fold via cos(fold) >= cos(fold_max), tilt via sin, hinge heights linear (eliminated exactly). Gauges: FourierPlanar largest normal component pinned; FourierXYZ phase pinned + relative speed within +-0.5 of the mean (`CoilArclengthResidual`, `LinearGrid(N=100)`). kappa_MS is never enforced |
| inner Hessian | `{"hessian": "secant", "finish_steps": 5}` (default; not revisited) |
| variable scaling | `x_scale="jac"` (default). Basin sensitivity is handled by multistart where it matters, not by a new scaling |
| run-to-run spread | report best-of-starts with the spread where the experiment's claim depends on it: the faces sweep and the Jorge QI stage 2 (comparison with planar). Each section states its starts |
| seeds (decided 2026-11-19) | **perturbed shapes**, the same rule in every experiment: seed 0 (faces) / seed 1 (s3, s4) is the base circle start; every other seed is that start's FourierPlanar coils with a seeded, in-plane, low-mode shape change (`experiments/perturb_coils.py --params r_n --modes 3`: every unique coil's r_n in modes \|n\| <= 3 along one random normal direction, scaled so the largest point displacement is exactly 0.5 a), and every class of a seed (FourierXYZ, arcs) is fitted from that seed's planar coils. Faces arcs also keep their hinge rotation per seed. Reason: r/a steps of a few percent gave near-identical starts (plotted 2026-11-19; RR-02's r/a seeds reached the same coils within mm). In-plane only, because tilting or shifting coils swings neighbours into each other (d_cc 0.2 at 0.5 a) and links them at 1 a. At 0.5 a on precise_QA: unlinked, d_pc 0.92-1.03 of the bound (comparable to the arc2 starts' 0.93); 1 a cut d_pc to 0.75. Starts need only be unlinked; feasibility is reported. Figures: `experiments/*/starts_figs/` (`plot_starts.py`) |
| bounds (decided 2026-11-17, **per configuration since 2026-11-19**) | **Gil et al., PRE 114, 025202 (2026) (`paper/experiments/reference/AugLag_SIMSOPT.pdf` (untracked)), the set Gil used for the same kind of configuration**, scaled by f = a / a_ref with the plasma's own a; kappa_MS (Gil's MSC) and force caps not used; every bound scales, d_cc included; **the scaled values are then rounded to the nearest 2-significant-figure number** (decided 2026-11-30; the QA files keep the set's d_pc = 2 d_cc; each file's note keeps the unrounded values). Gil gives no single bound table: Table III is QH-only and lists *achieved* values (No. 1-3, Wiedman), Table I is a generic rough list. **QA set** (Sec. III A, p. 5: the Kaptanoglu thresholds for the Landreman-Paul QA at R0 = 1 m, A = 6, a_ref = 1/6 m): per-coil length 5.0 m (25 m per half period over 5 coils; also Gil's 4-coil Table II L20 run, 20 m over 4 coils, so the same per-coil value for 4 and 5 coils/hp), kappa 12 /m, d_cc 0.083 m (0.50 a), d_pc 0.166 m (1.0 a). **QH set** (Sec. III B, p. 9, Landreman-Paul QH at reactor scale, a_ref = 1.7 m): stated bounds d_cs >= 1.5 m (0.88 a) and kappa <= 1 /m; 160 m per half period (No. 1 and No. 3 both sit there), split evenly over the unique coils of a half period; d_cc 0.8 m (0.47 a) is No. 1's achieved value (Gil states no d_cc bound for QH; stated as such). **QI**: Gil's QI example (Stellaris, Table IV) gives only "thresholds similar to Proxima's coilset", so Jorge uses the QH set with a length exception (4.2). Files: faces sweep `faces_precise_QA.json` (QA set) and `faces_precise_QH.json` (QH set), DESC's a; designs B and F `gil_qa_a0p12.json` (QA set at a = 0.12 m, where the plasma is placed; absolute, so the plasma's later a does not move them); Jorge `gil_jorge_L40.json`. Retired: the poster's near-axis set (`fa_qa2_a0167`, `qi_jorge2022`), `rr02_precise_{QA,QH}.json` (RR-02 put the QH set on precise_QA), and the 2026-11-17 drafts `gil_a0p12_nc{4,5}.json` (QH set on the QA designs). Relative to the QH set, the QA set allows ~1.3-1.6x the length per coil (more slack for the 5-coil design) and ~18% more curvature, and asks ~6% more coil-coil and ~13% more plasma-coil clearance. **The production results are not expected to match the poster's**; the agent confirms each bounds file with the user before the first run that uses it, and discusses any major performance regression (B.n, QS, iota, nested surfaces) with the user before going on |
| grids | moderate, what a practitioner would pick, not convergence-driven densities: curvature on `LinearGrid(N=300)` (`--curv-grid linear --curv-n 300`; misses interior |kappa| peaks by up to 0.12%, accepted); the dense check stays the judge of feasibility. Every section states its grids |
| hinge turning-angle cap | **implemented 2026-11-17**: `HingeTurningAngle` (`desc/objectives/_piecewise_planar.py`): per hinge, the angle between the tangent arriving from one arc and the tangent leaving into the next, from the closed-form arc end tangents (transverse and polar arcs), bounded through its cosine; B rows per coil; no frozen orientation. `stage2.py --turn-max deg`, optional weighted term `single_stage.py --turn-max` (tolerance 2% of the cap). **Off by default**; an experiment uses it only after it has been discussed for that experiment (so far: the faces sweep). Always reported: `turn_deg` per coil in every arc run's logs and `result.json`, `corner_deg` in `faces/score.py` (equal to RR-02's corner_deg on its 98 arc optima to 6e-6 deg). Tests in `tests/test_piecewise_planar.py` |
| coil-coil distance | `CoilSetDistanceRows` (unsigned top-k node-pair rows, each a lower bound: node distance minus a gap). Rows exist within `--cc-sel` x d_cc (2.5). `--cc-gap coils`: the node grid is chosen at build so the gap is <= 2% of d_cc (`--row-n` unused); `--cc-gap bounds`: 2 `--row-n` + 1 nodes per coil, gap from `node_gap_estimate`. Every section states `--cc-gap`, `--row-n` where used, `--cc-k` (starting k) |
| plasma-coil distance | upstream hard minimum first (`--pc-mode min`: `PlasmaCoilSetMinDistance`, plasma `LinearGrid(M, N, NFP)` from `--pc-plasma-mn`, default 32 x 32 over the full surface, coil nodes 2 `--pc-row-n` + 1 per coil, default 513). Switch to top-k rows (`--pc-mode rows`) **only with user approval**, after evidence of a stall (inner subproblems ending non-KKT while d_pc is active). Every section states the starting `--pc-k` and plasma grid it would use. The rows subtract the grid gap (node spacing and surface curvature), so they are conservative: a run that binds d_pc ends about one gap above the bound (64 x 64 on precise_QA: 21-24 mm, 12-14% of d_pc; 128 x 128: 5.5 mm, 3%; 32 x 32: 82 mm, 48%). That gap is a worst case over the whole grid; `--pc-gap` sets it explicitly (measured error at 32 x 32 on binding coilsets: 0.2-2.5 mm). **Rows in s1 since 2026-12-01 (user)**: section 1.4 |
| top-k slot rule | the starting k must hold every in-band candidate at the start with margin; `run.log` prints `active X of k` at build and the dense check flags overflow. On overflow the closest rows are kept, but raise k and rerun rather than accept it |
| link stop (decided 2026-11-30, user) | `stage2.py` checks the coils' linking numbers every 25 accepted inner steps (`--link-check-every`, `dense_check.linked_pairs` on 129-node polylines) and stops a run once a pair is linked; the records are written as usual, `result.json` `solver.link_stop` holds the step and the pairs. Not a guard: it changes nothing for a run that stays unlinked, only saves the compute of a run that would be rejected |
| link guard | off. The agent may propose `--exp-pair-rows signed --link-mu 1e8` **to the user** after a run ends linked; it is turned on only with approval, and then for every run of that experiment. **On in s1 since 2026-12-01 (user)**: section 1.4 |
| dense check (judge of every run) | `paper/experiments/tools/lib/dense_check.py`, independent of the solve grids: length by composite GL 48 per arc; |kappa| on 2000 nodes per arc (smooth coils `LinearGrid(N=2000)`); d_cc and d_pc between coil polylines of 2001 nodes and the full boundary on 256 x 1024 points; linking numbers on 129-node polylines (|Lk| > 0.5). **Feasible = within 1% of every bound and unlinked** (decided by the N = 300 curvature rule: the solve sees |kappa| up to 0.12% low; RR-02 used the same 1% reading); strict margins are always reported |
| B.n metrics (three, never mixed) | (i) **stage-2 / dense**: mean |B.n| / mean |B| and max |B.n| / mean |B| over one field period, unweighted, on a uniform grid of max(96, 4 M_grid + 1) theta x max(72, 4 N_grid + 1) zeta (precise_QA/QH 96 x 72; designs B, F at basis 14: 113 x 113; Jorge 96 x 113), coil source GL 24 per arc / `LinearGrid(N=400)`; (ii) **free boundary**: area-weighted rms of B.n / <|B|> on `LinearGrid(2 M_grid, 2 N_grid)`, coil source GL 64 per arc (`free_boundary.py`); (iii) the single-stage objective (`VacuumBoundaryBn`, section 2). Every table names which one it shows |
| acceptance (every run) | solver success (gtol KKT); dense check feasible (row above); unlinked; coils rendered and judged tidy (no intertwining, leaning or crowding) before a result is called better |
| machine | one heavy job at a time on the laptop under `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0`; Modal only where a section says so; confirm the run list and settings with the user before launching |
| records | **layout (2026-11-19; self-contained since 2026-11-30): `paper/experiments/s<N>_<name>/`**, one folder per section (tools in `experiments/tools/`, linked into each section's `code/`; inputs in `experiments/inputs/`) with its drivers, `README.md`, `LOG.md` (every launch and decision), `runs/` and `findings.md` (`experiments/README.md`). Every step folder keeps `launch.txt` (date, commit, dirty files, exact command), `stdout.log`, `DONE`; stage-2 runs also `cmd.txt`, `commit.txt`, `run.log`, `outer.json`, `result.h5`, `result.json`. Text records are tracked in git, `.h5`/`.npy` are not. Each section names its summary table |

## Order and pre-launch to-dos

Run order: section 2 (designs B, F) -> section 3 (on F's fold-60 rung) and section 4 (independent) -> section 1 (largest
compute) -> optional experiments. Sections 1 and 4 can start whenever their to-dos are done.

Pre-launch to-dos as of 2026-11-20 (live status: `experiments/README.md`, the board; this table is not updated
further):

| to-do | for | state |
|---|---|---|
| turning-angle constraint (section 0) | 1 | **done** 2026-11-17 |
| `run_sweep.sh`: caps, seeds, N = 300 curvature, QH maxiter 1600, per-configuration bounds | 1 | **done** 2026-11-19 |
| per-configuration bounds files; `gil_qa_a0p12.json` confirmed by the user | all | **done** 2026-11-19 |
| seeds: perturbed shapes (section 0), faces and Jorge built | 1, 4 | **done** 2026-11-20 (replaced the r/a starts) |
| s3 drivers; hinged starts at the z = 0 crossings (no lens builder) | 3 | **done** 2026-11-19; starts after 2 |
| s4 drivers (ladder -> C, controls, trace) | 4 | **done** 2026-11-19 |
| flatten the near-axis MixedCoilSet (`lib/flatten_coils.py`, in `2_fb12.sh`) | 2 | **done** 2026-11-19 |
| dry builds of every driver (`DRY=1`, `PROBLEMS.md`) | all | **done**: s1 QA, s4, s2 steps 3-4 (prototype); s1 QH open |
| Modal wrapper (`experiments/cloud/`) | 1, 2 | **done**, local test passes; Modal smoke test open |
| near-axis step 1, first order (2.1) | 2 | open: the user's go |
| render Jorge starts / R0 against the bounds; user confirms (4.2) | 4 | open |
| faces figure layout | 1 | deferred (user) |

## Template (every section has these fields)

1. **Claim**: what the experiment shows, and the figure/table it feeds.
2. **Problem**: equilibrium (vacuum or not), bounds file and its convention/provenance, coils per half period, coil
   classes (representation, B, M, hinge rules, fold cap, current band), objective and its grid.
3. **Starts**: files, how they were built, number and kind of seeds, what varies between seeds.
4. **Solver**: AL settings, maxiter, distance terms with their grids and starting k, link guard, any deviation from 0.
5. **Driver**: exact commands in order, environment variables, memory cap, device and expected wall time.
6. **Outputs and metrics**: run layout, scoring function and grid, the summary table.
7. **Acceptance**: per-run checks, coverage required, poster reference and how to read a difference.
8. **Escalation and open items**: what the agent may change only with approval; what is still undecided.

Status per section: DRAFT (being discussed) / READY (agent may run) / DONE (results in `findings/`).

---

## 1. Faces sweep: field error vs number of planar faces (precise_QA, precise_QH)

Status: **READY once the new starts are built and the compute is chosen** (all settings decided 2026-11-17; drivers
in `experiments/s1_faces/`, 2026-11-19; figure layout deferred).

**Poster reference**: `DESC2-poster/deliveries/RR-02/README.md` (request `DESC2-poster/requests/RR-02.md`):
110 runs on Modal A100, 22.8 GPU-h, `pareto.csv`.

### 1.1 Claim
B.n falls with the number of faces N toward the smooth-coil floor; knee at small N; seed spread shown at each N.
Poster (RR-02, median over seeds, relative to the FourierXYZ N 8 floor): precise_QA planar 17.9x, N = 2 1.9x,
N = 3 1.12x, N >= 4 within 2.6%. precise_QH: N >= 5 arcs fell below the smooth floor through uncounted ~120 deg
hinge corners. Both configurations are in the paper.

### 1.2 Problem
- Equilibria: `desc.examples` precise_QA (NFP 2) and precise_QH (NFP 4), both vacuum (`--vacuum`).
- Coils: 4 per half period (16 on QA, 32 on QH). Classes: `planar1` FourierPlanarCoil N 8; `arc2`-`arc8`
  PiecewisePlanarArcCoil B = 2..8, M 5, free hinges (no height or tilt terms); `modular` FourierXYZCoil N 8 with
  the port's phase pin and relative-speed bounds +-0.5 (`CoilArclengthResidual`; RR-02's modular coils had no speed
  bound: state it).
- Objective: QuadraticFlux (section 0), eval `LinearGrid(M=25, N=25)`, coil field only; Biot-Savart source GL 24 per
  arc (arcs: 48-192 nodes per coil for B = 2-8) and `LinearGrid(N=50)` (planar1, modular).
- Constraints (hard): L per coil, max |kappa| (LinearGrid N = 300, within faces: hinge corners carry no curvature),
  d_cc, d_pc, sum of currents fixed, each current within 1 +- 0.5 of the mean, turning-angle cap per the design matrix (1.8); free hinges only; no fold cap.
- **Not enforced: kappa_MS** (decision (b), 2026-11-17). The paper uses Gil's set without kappa_MS, as in every
  other example. Consequence to state: RR-02 found kappa_MS the binding budget of the QH smooth coils (relaxing it
  x1.2 lowered their B.n 8.4%), so QH numbers are not comparable with RR-02's.
- Bounds: per configuration (section 0, decided 2026-11-19; checked against the PRE). **precise_QA: Gil's QA set**
  (Sec. III A), f = a / (1/6 m) = 1.03067 with DESC's a = 0.171778 m: L 5.2 m, kappa 12 /m, d_cc 0.085 m,
  d_pc 0.17 m (rounded from 5.1534, 11.643, 0.08555, 0.17109), file `inputs/bounds/faces_precise_QA.json` (before rounding, the same numbers as the `sweep_910` set,
  `precise_qa_sweep910.json`, which was this set all along). **precise_QH: Gil's QH set** (Sec. III B), f = a/1.7
  with a = 0.124334 m, 160 m x f over 4 coils: L 2.9 m, kappa 14 /m, d_cc 0.059 m, d_pc 0.11 m (rounded from 2.9255, 13.673, 0.0585, 0.1097), file
  `faces_precise_QH.json` (= `rr02_precise_QH.json` without kappa_MS). Against RR-02's precise_QA bounds (the QH
  set put on QA: L 4.04, kappa 9.90, d_cc 0.0808, d_pc 0.1516) the QA coils get +27% length and +18% curvature,
  but -6% coil-coil and -13% plasma-coil room: **QA numbers are not comparable with RR-02's** (nor are QH's, by
  kappa_MS above).

### 1.3 Starts
Rule (2026-11-17): **every class gets the same number of seeds, each from a distinct start**. **Changed 2026-11-19
(user): perturbed shapes** (section 0 seeds row). `inputs/starts/faces_pert/<CFG>_s<k>/`, built by
`experiments/s1_faces/build_starts.sh`, QA k = 0..3, QH k = 0..7, the same seeds for every class:

- s0: the base circles (QA r/a 3.2, QH r/a 2.5; 4 per half period, FourierPlanar N 8), every class as before
  (copied from `inputs/starts/faces/<CFG>_s0/`).
- k >= 1: s0's planar1 with an in-plane low-mode shape change of 0.5 a (perturb seed k), then modular (FourierXYZ
  N 8) and arc2-arc8 (chord fit, M 5) fitted from it.
- Arcs: hinges at equal parameter intervals from s = f/B, f the seed's hinge rotation: QA 0, 1/4, 1/2, 3/4; QH 0, 1/4,
  1/2, 3/4, 1/8, 3/8, 5/8, 7/8 (as RR-02's rotation seeds).
- Each seed folder: `seed.json` (r/a, amplitude, perturb seed, hinge phase) and `score_<class>.json` (dense check
  against `faces_precise_<CFG>.json`). Registered in `MANIFEST.sha256`.

Superseded (kept as provenance in `inputs/starts/faces/`): the r/a seeds (QA s1-s4, s8; QH s1, s2, s10-s14) and the
rotation-only arc seeds. The 2026-11-19 dense check of the circle starts against the QA set is in
`experiments/s1_faces/LOG.md` (the QA circle window is r/a ~3.2-3.35; QA arc2 at r/a 3.2 starts d_pc-infeasible,
0.93).

### 1.4 Solver
Section 0 defaults, with `--current-band 0.5 --maxiter 800` (QA and QH), `--curv-grid linear --curv-n 300`, `--eval-mn 25,25`, `--field-n 50`.
Coil-coil rows: `--cc-gap coils --cc-sel 2.5 --cc-k 80000`, **QH arc2 `--cc-k 160000`** (node grid set at build, gap
<= 2% of d_cc; starting k RR-02's value). Plasma-coil: **top-k rows**, `--pc-mode rows --pc-plasma-mn 32,32 --pc-gap
0.003`, **`--pc-k` 20000 on QA, 40000 on QH** (half grid, 513 nodes per coil, a 3 mm margin per row). The k values are
from worst-case dry builds (2026-12-01, user; the seed of each class whose start is closest to the plasma, and the arc2
seed with the closest coils): QA at most 27545 coil-coil and 1824 plasma-coil rows in band at the start; QH seed 7
(starts at d_pc 0.37 of the bound) 23899-25045 plasma-coil rows in every class, QH arc2 s7 111841 coil-coil rows (other
QH classes <= 24351). **Link guard on**: `--exp-pair-rows signed --link-mu 1e8`. Both
decided 2026-12-01 (user), below.

**Plasma-coil rows and the link guard, decided 2026-12-01 (user).** Evidence (`s1_faces/LOG.md`, 2026-12-01; the first
QA batch on the cluster, 47 runs, and local runs with per-step diagnostics, `stage2.py --verbose 3`):
- *Stall.* Every planar1 run and every arc2/turn30 run ended "subproblems repeatedly stalled" with d_pc at 0.983-0.997
  of its bound (infeasible at 1% for arc2/turn30/s2). The inner trace shows a kink: after ~85 healthy steps every step
  needs 2-4 damping increases, the LM damping climbs from 1e-3 to 1e10 and beyond while accepted steps keep ratio ~1, and
  the subproblem stops at a step of 1e-14. The hard minimum on the 32 x 32 grid has many near-tied closest pairs for a
  coil pressed against the plasma. With the rows the same runs converge (KKT, no stall, damping <= 1 apart from single
  spikes up to 4.5 that recover within a few steps) and are feasible: planar1/s0 2.84e-2 at 128 x 128 (hard min:
  2.82e-2, infeasible); arc2/turn30/s2 4.57e-2 at 64 x 64 (hard min: 4.75e-2, infeasible).
- *Grid and margin.* Each row is node distance minus a gap; the default gap is a worst case (largest cell diagonal and
  largest surface curvature anywhere, x 1.5): 5.5 mm at 128 x 128, 21 mm at 64 x 64, 82 mm at 32 x 32, so the runs end
  that far above the bound (planar1 d_pc 1.031 / 1.121; 64 x 64 cost 3% in B.n) and 128 x 128 took 10x the hard min's
  time. The measured error of the 32 x 32 grid against the dense check on four binding coilsets was 0.2-2.5 mm, so the
  margin is set to 3 mm (`--pc-gap 0.003`, 1.8% of d_pc) on the hard minimum's 32 x 32 grid: planar1/s0 then converges
  (KKT, 9 outer / 341 inner, 590 s locally, the hard min's time), 2.83e-2, feasible (dpc 1.010, dcc 0.996, L 1.000).
  The rows can need more inner steps than the hard min (arc2/turn30/s2 at 64 x 64: 760 of the 800); runs stopped by
  maxiter are reported (1.7). Not yet run with these settings: arc2/turn30/s2, where the 32 x 32 error was largest
  (2.5 mm); the dense check judges every run.
- *Linking.* arc3 s2 (every cap) and arc4 s1, s2 were stopped linked (the link stop). arc3/nocap/s2 with the rows and no
  guard links in its **first** inner step: the first step moves the coil parameters by up to 1.1 (damping 0.064, penalty
  mu = 10) against a coil spacing of ~0.11 m, carrying a pair (and its symmetry images) through each other, which no
  unsigned distance row sees. With the guard the same run converges unlinked, 5.19e-4 (seeds 0, 1, 3 without the guard:
  4.0-4.5e-4). As in 2026-11-17's run 8a (`s2_designs/background/8a_basins.md`) the guard keeps steps healthy; its rows
  also enter the `x_scale="jac"` column norms, so it changes the path as well. Alternative not taken: a smaller first
  step (larger initial damping or a step cap), a solver change that would need its own tests.
The first QA batch (hard minimum, no guard) is superseded; every s1 run is redone with these settings.

**QH maxiter 1600 -> 800, decided 2026-11-30 (user)**, to keep the sweep within a reasonable share of the cluster
allocation. Reason it was 1600: 7 of RR-02's 8 non-converged runs were QH arc6-8 at 800. Measured 2026-11-30 on
RR-02's records: the capped QH runs' B.n sits inside the converged runs' spread (the two best arc8 runs were capped
ones), but they stopped mid-subproblem at violation 1.4-2.7e-4, optimality 3-7e-5 (the converged ones needed 13-14
outer iterations, ending in many 1-4-step outers that take the violation from ~1e-4 to ~1e-6). So 1600 buys a KKT
certificate, not B.n. Unconverged runs are accepted under 1.7's rule below.

Differences from RR-02 to state in the paper: plasma-coil top-k rows (RR-02: the poster's smooth distance field,
`--pc-spacing 0.02`); the link guard is the same as RR-02's (`--link-mu 1e8`); kappa_MS not enforced; turning-angle caps; QH maxiter;
precise_QA bounds (Gil's QA set; RR-02 used the QH set on QA).

### 1.5 Driver
`[CAPS=...] [SEEDS=...] [CLASSES=...] bash paper/experiments/s1_faces/run_sweep.sh QA QH`; scoring by `s1_faces/score.py`, table by
`s1_faces/table.py`. Compute: Modal or a cluster, chosen by the experiment agent (RR-02: QA 6-20 min, QH 7-28 min per run
on an A100). Run count: QA 7 arc classes x 4 seeds x 4 caps + 2 x 4 = 120; QH 7 x 8 x 4 + 2 x 8 = 240; 360 runs,
~70 A100-h at RR-02's rate (the capped runs may be slower).

Before launch (code): `run_sweep.sh` must loop over the caps (`stage2.py --turn-max deg`; done in the library and
driver) and take the seed list per class (arcs and planar/modular use different seed folders) and pass the curvature
grid, QH maxiter. `score.py` already reports `corner_deg` (the largest turning angle) next to `fold_deg_max`.

### 1.6 Outputs and metrics
`paper/experiments/s1_faces/runs/<cfg>/<class>/<cap>/s<seed>/` with `score.json`: B.n metric (i) of section 0 (bn_mean / bn_max, plus
bn_rms) on one field period, 72 (phi) x 96 (theta), unweighted, coil field only; margins against the bounds (L, kappa, d_cc, d_pc); `fold_deg_max`,
`corner_deg`; dof per coil. Table: one row per run (RR-02's `pareto.csv` columns + `hinge_phase`, `corner_deg`).
Figure: bn_mean vs N, per-seed points, best-of-seeds line, smooth floor at the best modular run.

### 1.7 Acceptance
Per run: unlinked, feasible on the dense check (within 1%), and either converged (gtol KKT, optimality and violation
< 1e-6) or stopped at maxiter (decided 2026-11-30, user: accepted, with the final optimality and violation reported
per run and the run marked unconverged in the table and figure). Coverage: QA >= 3 accepted seeds per class, QH >= 2. Render the best run of each class. Reading against
RR-02: neither configuration is a like-for-like comparison (QA: Gil's QA set instead of RR-02's QH-derived set;
QH: no kappa_MS); compare shapes of the curves (knee, floor ratios), not B.n values.

### 1.8 Design matrix (decided 2026-11-17)

Free hinges only (no level or z = 0 arms: `HingeLevel` / `FixHingeHeight` put every hinge of a coil at one height,
which collapses faces for B >= 3). No fold cap (measurement below). For each arc class:

    multistart seeds (QA 4, QH 8)  x  turning-angle cap in {none, 90, 60, 30} deg

planar1 and modular: multistart only (no hinges). The cap values are the same for every N. The starts are the
uncapped ones. Measured 2026-11-17, the starts' largest corners (same for every seed and both configurations):
arc2 31.7, arc3 12.5, arc4 7.7, arc5 5.6, arc6 4.5, arc7 3.7, arc8 3.2 deg. So every start satisfies the 90 and 60 deg
caps, and only arc2 starts 1.7 deg over the 30 deg cap (the AL starts from an infeasible point there; note it). Figure layout deferred; it shows the caps and the multistart spread together.

Measurement 2026-11-17 (RR-02 arc optima, `fold_cos` on the ported code; corners from RR-02's `score.json`), medians
over seeds:

| | arc2 | arc3 | arc4 | arc5 | arc6 | arc7 | arc8 |
|---|---|---|---|---|---|---|---|
| QA corner (tangent turn) deg | 121 | 73 | 39 | 29 | 13 | 12 | 12 |
| QA fold, oriented (as ArcFold) deg | 80 | 87 | 100 | 152 | 164 | 165 | 164 |
| QA plane angle, unoriented deg | 80 | 87 | 87 | 89 | 82 | 82 | 86 |
| QH corner deg | 113 | 120 | 115 | 131 | 128 | 122 | 121 |
| QH fold, oriented deg | 88 | 140 | 148 | 143 | 150 | 151 | 145 |

For B >= 3 the fold (angle between consecutive face planes) does not track the corner: QA arc6-8 have 12 deg corners
but planes ~80-90 deg apart, because the plane of a nearly straight face is set by its small bulge and can point
anywhere. Every RR-02 optimum has folds >= 80 deg in every class, so any cap below that binds on every class, and for
many faces it restricts how the face planes rotate, not how sharp the corners are.

---

## 2. The two QA designs, B and F (rebuilt through one pipeline)

Status: **READY** (bounds `gil_qa_a0p12.json` confirmed by the user 2026-11-19; drivers in `experiments/s2_designs/`) (decided 2026-11-17; bounds changed to the paper
convention, simplified pipeline). The planar/hinged/free comparison (section 3) runs on design F's equilibrium, so it
comes after this.

**Poster references**: `inputs/references/design{B,F}/` (eq, coils, bounds), full packages and chains in
`DESC2-poster/coil_sandbox/from_axis/final/design{B,F}/` (`REPRODUCE.md`, `METRICS.md`).

| | design B (poster) | design F (poster) |
|---|---|---|
| coils | 4 per half period, B = 2, every hinge on z = 0, no fold cap | 5 per half period, B = 2, every hinge on z = 0, fold <= 60 deg |
| iota (axis -> edge) | 0.237 -> 0.218 | 0.383 -> 0.351 |
| A | 7.26 | 7.59 |
| QS L2 at rho .25/.5/.75/1 | 0.23/0.28/0.49/0.90 % | 0.27/0.32/0.49/0.97 % |
| final B.n rms (free boundary) | 8.7e-6 | 3.8e-5 |
| lineage | near-axis `li_qa2_iota0.30` -> fb basis 12 (repairs) -> single stage k 1..6 -> basis-14 re-solve -> fb14 -> polish x2 -> fb14 | near-axis `nc5_s4` (hinge band) -> D -> E (fold <= 60) -> E snapped to z = 0 -> single stage -> iota-floor redo (0.36) -> fb14 -> polish -> fb14 |

### 2.1 Pipeline (PORT_PLAN 9, simplified 2026-11-17; the same for both designs)

1. **Near-axis state under the paper bounds** (CPU, minutes). **First order first (decided 2026-11-19, user)**: the
   near-axis stage uses first-order information only, unless that fails the gate below; the second-order machinery
   (B20 rows, grad grad B matching, B2c) is not used if first order works.
   - Default (`experiments/s2_designs/1_near_axis.sh D`): a **cold first-order start** (the recipe's stage 1,
     `near_axis/refs/s1_qa2_z0_s2`) straight under the paper bounds, `run_na2.py` with only `--nfp 2 --mode z0
     --nc 4|5 --order 1 --iota 0.30|0.42 --axis0 "1,0.15;0,-0.10" --eta0 0.6 --seed 2 --a 0.12 --dpc 0.12
     --dcc 0.06 --Lmax 3.6 --kmax 17 --emax 6.0 --maxiter 600` (B | F; every other flag at its default, i.e.
     off). Objective: coil B and grad B on the axis vs the first-order QS field, the iota row, the axis length;
     coil bounds as penalties (weight 100). `--a` is also the radius of the near-axis surface the plasma-coil
     clearance is measured on, so it matches the plasma placement below.
   - Fallback (`ORDER=2 1_near_axis.sh D`, only if the gate fails, with the user): continue the saved second-order
     state with the new bounds (`tools/cont.py`: every saved argument, second order, penalty weight 100). States:
     B `inputs/near_axis/li_qa2_iota0.30` (4 coils/hp, iota 0.30); F `inputs/near_axis/nc5_s3` (5 coils/hp, iota
     0.42, z = 0, no fold term). Outputs `runs/D/1_near_axis_o2/`, `2_fb12_o2/` (`NA_STEP=1_near_axis_o2
     2_fb12.sh D`), side by side with the first-order path.
   - Note: step 2 already uses first-order information only (pyQSC surface from the axis and eta_bar; no B2c), so in
     the poster pipeline the second order only shaped the near-axis coils.
   - **Gate** (after step 2, per design; report the numbers to the user before step 3): the near-axis run converged
     with the coil margins within a few % of the bounds (penalties) and unlinked; the basis-12 free boundary
     converged with nested surfaces to the edge (Poincare plot of `score_fb.py`); iota in the design's window (B edge
     above 0.22, F above 0.36, or near enough for the single stage's iota floor to pull it in); A near [6.6, 7.6];
     QS L2 at rho .25/.5/.75/1 reported (the single stage improves QS; no fixed threshold). If the gate fails, run the
     fallback and compare the two at step 2, then decide with the user.
   Log the coil margins before and after (`margins.txt`).
2. **Near-axis -> DESC -> free boundary at basis 12** (`tools/score_fb.py`, as the poster's B and D):
   `score_fb.py runs/STATE_gil --LMN 12 --a 0.12 --shells 2,4,6,8 --maxiter 60 --repair`. pyQSC surface at
   r = 0.12 m -> fixed-boundary vacuum solve -> free-boundary shells |m|, |n| <= k (`VacuumBoundaryError`,
   proximal-lsq-exact), boundary repair before every shell after the first. Coils: folded near-axis coils ->
   `PiecewisePlanarArcCoil` B = 2, M 5, saved as a MixedCoilSet: **flatten** to one CoilSet(NFP, sym) before step 3
   (`CoilSetDistanceRows` fails on a MixedCoilSet; `inputs/starts/faces/flatten.py`).
3. **Single stage** (`single_stage.py --bounds gil_qa_a0p12.json`, 2.3), basis 12, k = 1..6.
4. **Stage-2 polish on the single stage's own equilibrium** (`eq_k6.h5`, basis 12, the one the coils were
   co-optimized with; `stage2.py`, 2.3), best of 3 (2.2.6).
5. **Free boundary at basis 14** with the polished coils: `free_boundary.py EQ_k6 COILS OUT --LMN 14 --shells 14
   --maxiter 60 --solve-tol 1e-8 --chunk 400 --bounds gil_qa_a0p12.json` (`--LMN 14` re-solves at basis 14 first): the final
   equilibrium.
6. **Metrics and trace**: `metrics/make_metrics.py` (all stages, including the dense trace) on 5's equilibrium and
   4's coils.

Poster pipelines, for the paper's record (`DESC2-poster/.../final/design{B,F}/REPRODUCE.md`): B took a 9-run near-axis
lineage, a basis-12 free boundary with a manual repair, the single stage, a basis-14 re-solve, a basis-14 free
boundary, two polishes (the second with bound back-offs) and a final basis-14 free boundary; F went through the
intermediate designs D (hinge band) and E (fold <= 60) before its own z = 0 single stage, an iota-floor redo, two
basis-14 free boundaries and a polish. The simplified pipeline drops the intermediate designs, the free boundary
before the polish, and the back-offs.

### 2.2 Decisions (2026-11-17)

1. **Anchors** (changed 2026-11-19: first order first, 2.1 step 1): a cold first-order near-axis start under the
   paper bounds; the saved second-order states (B `li_qa2_iota0.30`, F `nc5_s3`; full arguments in each state's
   `json["args"]`, lineage in `DESC2-poster/.../final/design{B,D}/REPRODUCE.md`) are the fallback. Near-axis coil
   bounds stay penalties (weight 100), stated as such: the near-axis coils are only a start, and the polish restores
   hard feasibility. (Hard near-axis bounds are not pursued for the paper.)
2. **What distinguishes them**: B is the low-iota minimal design (4 coils/hp, no fold cap). F carries a **fold-cap
   ladder 60 -> 45 -> 30 deg** (how tight the fold can get). F60 runs the full pipeline. The 45 and 30 rungs are
   optional detail (decided 2026-11-17): each is a stage-2 polish at the tighter cap from the previous rung's coils on
   F60's final equilibrium, then the basis-14 free boundary and metrics; a rung gets its own single stage only if
   its QS or B.n drops badly (discuss with the user first). If a rung cannot reach acceptance (2.4), the ladder
   stops there and that is the result.
3. **Bounds** (changed 2026-11-17; **per configuration since 2026-11-19**): `gil_qa_a0p12.json`, Gil's QA set
   (section 0) at a = 0.12 m (f = 0.72; absolute values): L 3.6 m per coil (the same for B, 4 coils/hp, and F,
   5 coils/hp: Gil's QA length is per coil), kappa 17 /m, d_cc 0.06 m, d_pc 0.12 m (rounded 2026-11-30 from 16.667, 0.05976, 0.11952; steps 1-3 of B and F ran at
   the unrounded values, every one of which is equal or tighter, so their results stand). The same file serves
   every stage that takes coil bounds: the near-axis continuation (2.1 step 1, as penalties), the single stage
   (weighted terms, 2.3), the polish and the F rungs (hard), and section 3. It replaces the 2026-11-17 drafts
   `gil_a0p12_nc{4,5}.json` (Gil's QH set on these QA designs: L 2.82 / 2.26 m, kappa 14.17, d_cc 0.0565,
   d_pc 0.1059), against which it gives +27% (B) / +59% (F) length, +18% curvature, +6% d_cc, +13% d_pc. Compared
   with the poster's `fa_qa2_a0167` (Gil's QH set at the near-axis a = 0.167 m with d_cc fixed at 0.04 m: L 3.9412,
   kappa 10.174, d_cc 0.04, d_pc 0.1478, in which every poster design sits at the length bound with d_cc
   0.041-0.045 m): length -9%, kappa +64% (looser), d_cc +49%, d_pc -19%. So the poster coils violate the new d_cc
   by ~25-30% and are ~9% too long; the near-axis continuation has to open the coil gaps. **The results are not
   expected to match the poster's**; confirm the file with the user first, and discuss any major regression (2.4).
4. **Distances**: single stage uses smooth top-k rows for both terms (weighted least squares on a moving boundary;
   the plasma rows follow the boundary): starting `--cc-rows 40000 --pc-rows 32000` (driver defaults), `--rows-select
   1.6`, `--plasma-mn 40,40`. Stage-2 polish follows section 0 (plasma-coil hard minimum first; coil-coil rows).
5. **Uniform settings**: current band +-0.5 in the single stage for both (dropped from the stage-2 polish, decided
   2026-12-08 (user): "the coil current constraint seems unnecessary"); A in [6.6, 7.6]; iota floor =
   (nearest low-order rational below the edge) + 0.025: B 0.22 (edge clear of 1/5), F 0.36 (clear of 1/3);
   k = 1..6 at basis 12; the weights of 2.3 as the baseline (but see 7); final free boundary at basis 14;
   curvature on LinearGrid(N = 300) (section 0).
6. **Multistart at stage 5 only**: best of 3 polishes (different variable scalings or slightly perturbed starts),
   spread reported (8a: two KKT points 15x apart in B.n on F's polish).
7. **QS quality is a goal, not only a constraint.** Poster feedback: the QS of B and F (L2 0.9-1.0% at the edge) is
   not presentation quality. Where there is a trade-off, the agent should **give up some coil B.n to gain QS**: the
   coil field error of these designs is already very low (free-boundary B.n rms 1e-5 to 4e-5), so it has room. Levers
   in the single stage: larger `--w-qs`, smaller `--w-bn`, QS surfaces (`--qs-rho`), the A window. Be
   explicit: every variant tried is logged with its (QS L2 at the four radii, free-boundary B.n rms and max, iota,
   A, eps_eff) next to the baseline, and the summary states which trade-off was taken and why. Reference point for
   "presentation quality": precise_QA scored by the same `metrics/make_metrics.py` QS metric. Limits: the polished
   coils must stay feasible, the edge trace clean, and the iota window kept.

### 2.3 Settings of each stage

**Single stage** (`single_stage.py`; `proximal-lsq-composite` on [eq, coils]): proximal constraints ForceBalance,
fixed Psi, p = 0, current = 0, boundary modes outside |m|, |n| <= k and R_00 fixed, sum of coil currents fixed, every
hinge at z = 0 (exact). Per k: maxiter 50, ftol = xtol = 1e-6, gtol 1e-8; inner equilibrium solves at tol 1e-6;
perturbation order 2; secant Hessian; `--repair-steps` (repair before every k, logged). Weighted least squares,
min 1/2 sum (w r)^2 with plain weights w (DESC's `weight`, residuals in physical units; bounded rows enter as their
violation). **Changed 2026-11-30 (user: plain weights, as in the literature)**: the weights were set as 1 / (tau x
scale) (a term at its tolerance tau costs 1/2); the values below are those of B's and F's step-3 runs rounded to 2
significant figures (exact values in the "step 3 used" column; steps 1-3 ran with them). Coil bounds
from `--bounds gil_qa_a0p12.json` (Gil's QA set at a = 0.12 m, 2.2.3), absolute, so they stay fixed while the boundary
moves:

| term | definition | weight (flag, value) | step 3 used (was tau form) | grid |
|---|---|---|---|---|
| B.n | `VacuumBoundaryBn`, rms B.n / <|B|> on the moving boundary, normalization frozen at the start | `--w-bn 320` | 318.3 (tau 5e-4, x 2 pi grid norm) | `LinearGrid(M=25, N=25)` on rho = 1; coil source GL 64 per arc |
| QS | `QuasisymmetryBoozer` (1, 0), unnormalized, one term per rho in .25, .5, .75, 1, same weight per surface | `--w-qs 180` | B 177.9, F 175.5 (tau 0.15 x the start's rms, / sqrt(4)) | `LinearGrid(2 M_grid, 2 N_grid)` per surface; Boozer M_booz = 2M, N_booz = 2N (DESC default) |
| aspect ratio | A in [6.6, 7.6] | `--w-A 14` | 14.08 (tau 0.01 x 7.1) | |
| iota floor | iota >= floor on 20 surfaces rho 0.05..1 | `--w-iota` B 450, F 280 | B 454.5, F 277.8 (tau 0.01 x floor) | `LinearGrid(M_grid, N_grid)` |
| volume | within +-2% of the start (`--vol-band 0.02`) | `--w-V 700` | B 683.8, F 705.6 (tau 0.005 x V0) | |
| L, kappa | <= bounds | `--w-L 28`, `--w-kappa 23` | 27.78, 23.41 (tau 0.01 x bound; kappa x the grid norm 0.256) | length composite GL 24 per arc; curvature `--coil-grid-n 300` (section 0; driver default 150) |
| d_cc, d_pc | smooth top-k rows, `--rows-select 1.6`, `--cc-rows 40000 --pc-rows 32000` (starting k); plasma rows on `LinearGrid(M=40, N=40, sym)` following the boundary with **`--pc-gap 0.002`** (decided 2026-11-19, user: the gap computed at build is a worst case, 112 mm = 94% of d_pc on F at 40 x 40, every row violated; the measured node-minimum error on the poster's B and F coils is <= 0.25 mm; `experiments/s2_designs/LOG.md`). Gaps and active rows are logged (ROWS lines) | `--w-cc 1700`, `--w-pc 840` | 1673, 836.7 (tau 0.01 x bound) | coil-coil node grid chosen at build (gap <= 2% of d_cc) |
| fold (F) | cos(fold) >= cos(fold_max) | `--w-fold 55` | 55.13 (cos tolerance 0.02 fold_max sin fold_max) | |
| current band | each current within (1 -+ 0.5) x mean | `--w-band 100` | 100 (tau 0.02 x 0.5) | |

QS levers for 2.2.7 are `--w-qs`, `--w-bn`, `--qs-rho` and the A window. The QS weight is now fixed, not relative to
the start's QS (the tau form scaled it by 1 / the start's rms), so a rerun from a better start asks for the same
weight, not proportionally better QS.

**Stage-2 polish** (`stage2.py`, section 0 otherwise; on `eq_k6.h5`, or F60's final equilibrium for the 45/30 rungs):
`--bounds gil_qa_a0p12.json --vacuum --fix-hinge-z 0 [--fold-max 60|45|30]
--maxiter 800 --curv-grid linear --curv-n 300 --cc-gap coils --cc-sel 2.5 --cc-k 80000` (F: `--cc-k 200000`, 147584
rows in band at F60's start, dry build 2026-12-08). **No current band in the polish (decided 2026-12-08, user):**
only the sum of the currents is fixed.
plasma-coil hard minimum on `LinearGrid(M=32, N=32)`, 513 nodes per coil. Fold sides from the start (default). No
bound back-offs (the poster's L x 0.9999, kappa x 0.995 are replaced by the 1% feasibility reading of section 0).
Best of 3: x_scale "jac" plus two variants chosen by the agent (e.g. `--options '{"x_scale": ...}'` or starts
perturbed by ~1 mm), recorded in each `cmd.txt`.

**Free boundary** (step 5): `VacuumBoundaryError` (coil field fixed, GL 64 per arc) with ForceBalance, FixCurrent,
FixPressure, FixPsi as proximal constraints, `proximal-lsq-exact`, ftol 1e-8, xtol 1e-10, gtol 1e-8, inner solve tol
1e-8; one shell k = 14.

**Compute**: Modal or a cluster, the agent's choice (single stage at basis 12 needed an A100 40 GB, ~1 h; basis-14
free-boundary shells 1.4-2.4 h on the laptop). Every boundary repair is logged (`repairs` in result/score json, one
REPAIR line each).

**Metrics** (`metrics/make_metrics.py`): QS = L2 and max of the symmetry-breaking Boozer |B| amplitudes / B_00 (%) at
rho .25/.5/.75/1, M_booz = 2M, N_booz = 2N, on `LinearGrid(2 M_grid, 2 N_grid)`; two-term f_C; eps_eff and Gamma_c
(Bounce2D, two resolutions); iota, shear, well, mirror ratio, elongation; coil margins (dense check); B.n metrics (i)
and (ii); dense field-line trace (traced iota and surfaces vs the equilibrium's).

### 2.4 Acceptance (per design, per F rung)
- Final coils: KKT at stage 5, feasible on the dense check, unlinked, rendered and tidy.
- Equilibrium: free boundary at basis 14 converged; iota window as designed; the zoomed edge trace shows nested
  surfaces out to the boundary (traced lines vs eq rho = 1; poster F's first version had the 1/3 separatrix at
  rho 0.94).
- The rebuild uses different bounds (2.2.3) and a different path (F especially: the poster went through D and E
  with a hinge band), so **the poster numbers are a comparison, not a target**. A major regression against the
  poster design (e.g. QS L2 more than ~2x worse at any radius, B.n more than ~10x, iota outside the window, or lost
  edge surfaces) is reported to the user and discussed before the agent goes on; QS gains per 2.2.7 are welcome.

### 2.5 Outputs
Per design: `paper/experiments/s2_designs/runs/{B,F}/<step>/` and per rung `runs/{B,F60,F45,F30}/<step>/` (s2_designs/README.md); `metrics/make_metrics.py` output
next to the poster's `METRICS.md`; a findings note with the QS-vs-B.n trade-off table.

---

## 3. Planar vs hinged vs free on design F

Status: **READY** (decided 2026-11-17). Runs after section 2.

Decided 2026-11-17: the equilibrium is the **final rebuilt design F at the fold-60 rung** (section 2; the 45 and 30
rungs are optional extra detail). The precise_QA control arm is **retired** (drop the `pQA` set from
`compare/run.sh`; its starts and `bounds_pqa.json` are in git history, deleted from inputs/ 2026-11-30). Claim: how much of the free
coils' B.n the hinged coils recover, against planar coils, at equal bounds on one equilibrium.

Poster reference (on E's equilibrium; its starts deleted from inputs/ 2026-11-30): mean B.n planar N 8 1.98e-2, hinged 5.9e-5, free
FourierXYZ N 8 3.1e-5 (planar ~300x worse, hinged within 1.9x of free); free coils from circles converged to E-like
shapes. Mechanism note: `DESC2-poster/.../designE/comparison/why/WHY.md` (m = 2 content of the current potential).

### 3.1 Problem
- Equilibrium: final design F, fold-60 rung (section 2), vacuum, fixed.
- Bounds: `gil_qa_a0p12.json` (Gil's QA set, as F, section 2.2.3). Objective, constraints, grids and solver: section 0
  and the stage-2 polish settings of 2.3 (current band +-0.5, maxiter 800, curvature `LinearGrid(N=300)`, plasma-coil
  hard minimum on 32 x 32 first, coil-coil rows `--cc-gap coils --cc-sel 2.5 --cc-k 80000` as starting k), identical
  for the three arms except the coil class and its own terms (hinged: `--fix-hinge-z 0 --fold-max 60`, fold sides from
  the start; free: phase pin and speed bounds; planar: normal pin).
- Arms (5 coils per half period each):
  - planar: FourierPlanarCoil N 8;
  - hinged: design F's class, PiecewisePlanarArcCoil B = 2, M 5, every hinge on z = 0, fold <= 60 deg;
  - free: FourierXYZCoil N 8 with the phase pin and relative-speed bounds +-0.5.

### 3.2 Starts (decided 2026-11-17: every arm cold, 4 seeds each; seed rule changed 2026-11-19: perturbed shapes)
- Seed 1: circles around the rebuilt plasma at r/a 3.4 (`tools/make_start.py --nc 5 --rep planar --N 8`). Seeds 2-4:
  seed 1's circles with an in-plane low-mode shape change of 0.5 a (section 0 seeds row). The free arm is fitted from
  each seed's planar coils (`--rep xyz --N 8`).
- Hinged arm: two-face arcs fitted to each seed's planar coils with **both hinges on z = 0**, at each coil's z = 0
  crossings (`experiments/tools/z0_hinges.py` -> `make_start --rep arc --B 2 --M 5 --hinge-s`, flattened), so
  `stage2.py --fix-hinge-z 0` moves them by ~0 (decided 2026-11-19, Claude, on a prototype on the poster's F: arcs
  fitted inboard-outboard had hinges up to 12 cm off z = 0 and the snap broke d_pc to 0.68; the z = 0-crossing
  arcs start at d_pc 1.31 with curvature 1.38 of the bound from the M 5 fit; `s3_compare_F/LOG.md`). The z = 0
  lens builder (`make_z0_start.py`) is not needed.
- Built by `experiments/s3_compare_F/build_starts.sh` into `inputs/starts/compare_F_rebuilt/` and added to
  `MANIFEST.sha256`.
- **Design point** (reported separately, not an arm): design F's own coils on this equilibrium (co-optimized with the
  plasma, so not a cold start).

### 3.3 Metrics and outputs
- Per arm: best-of-4 mean B.n, B.n metric (i) of section 0 (113 x 113 on F at basis 14), with the spread; max B.n;
  margins.
- Recovery: the fraction of the planar-to-free gap closed in log B.n,
  `R = log(planar/hinged) / log(planar/free)` from the best-of-seeds values (poster on E: R = 0.89). Also report the
  plain ratios planar/hinged and hinged/free.
- Field-line trace (`trace_lines.py --ntransit 150`, offsets 0.01-0.15 m outboard from the axis in 0.01 m steps,
  decided 2026-11-19) of the best run of each arm: do the planar coils hold nested surfaces?
- Runs in `paper/experiments/s3_compare_F/runs/<arm>/s<k>/`; summary table in a findings note.

### 3.4 Acceptance
Every run KKT, feasible on the dense check, unlinked, rendered; >= 3 converged seeds per arm. The poster ratios are a
comparison, not a target.

---

## 4. Jorge 2022 QI stage 2 (hinged C at a 2% cap; planar and free controls)

Status: **READY once the bounds file is confirmed with the user and the starts and cut-down driver exist** (decided
2026-11-17). Keep it simple: the quickest path to the result.

Equilibrium `inputs/equilibria/jorge_vac.h5` (Jorge 2022 one-period QI, vacuum, NFP 1), 12 unique coils per half period (24 in all), bounds
bounds `gil_jorge_L40.json` (4.2). Driver
`paper/experiments/s4_jorge/` (drivers per step, README). Poster record: memory `paper-scope-decisions` and
PORT_PLAN 9.4 (relax_vs_cap).

### 4.1 Path (decided 2026-11-17)
- **Hinged**: fold ladder with level hinges (+-0.025 m of the axis) 10 -> 20 -> 30 -> 45 -> 60 from `J_arc90`
  (= R0, poster 1.41e-2 / 17.5%), then **directly** tilt <= 20 deg + pointwise |B.n|/|B| cap 2% on R0 (one step;
  replaces the poster's A3 -> C_bn004 -> C_bn002 sequence; poster C_bn002 5.30e-3 mean / 2.3% max).
- **Planar** (FourierPlanar N 8) and **free** (FourierXYZ N 8, phase pin + speed bounds): controls.
- **Multistart** for every arm: 4 seeds (r/a around 3.6; the hinged arm's seeds carry through its ladder).
- Field-line trace (`trace_lines.py`, then `zoom_poincare.py`) of the best hinged run; poster C_bn002 nested out to
  offset ~0.18 m.

### 4.2 Decisions (2026-11-17)
- **Controls uncapped**: planar and free run once each per seed with no pointwise cap. Comparison on mean B.n
  (the cap moved the hinged mean only 6.43e-3 -> 5.30e-3); the hinged 2% max is reported next to the controls'
  uncapped max as a property of the hinged result.
- **Plasma-coil rows pre-approved for planar** on the poster evidence (P0/P0b: the hard minimum stalled every
  subproblem while d_pc was active): `--pc-mode rows --pc-plasma-mn 128,512 --pc-k 40000` (starting k; row gap
  5.8 mm on Jorge's boundary, curvature up to 100 /m), `--row-n 384`. Hinged and free arms: hard minimum first
  (section 0).
- **Bounds (decided 2026-11-17: option (i))**: `inputs/bounds/gil_jorge_L40.json`: the paper convention (section 0)
  at DESC's a = 0.12498 m (kappa 14 /m, d_cc 0.059 m, d_pc 0.11 m; rounded from 13.602, 0.05881, 0.11028) with one stated **exception, the
  length**: L = 40 m x f = 2.9407 m, rounded to 2.9 m per coil, Gil's per-coil value for 4 coils per half period. The convention's
  split (160 m x f over 12 unique coils per half period = 0.98 m) cannot enclose the plasma (a coil that clears it
  by d_pc needs >~ 1.5 m). Rationale for the paper: there is no settled bound set for QI coils. Provenance
  (corrected 2026-11-19 against the PRE): this is **Gil's QH set** (section 0), not a "Table III bound set"; Gil's
  only QI example (Stellaris, Table IV, a = 1.3 m, NFP 4) states no bounds, only "thresholds similar to Proxima's
  coilset". **Decided 2026-11-19 (user): keep the QH set.** The alternative considered: a QI set read off
  Stellaris No. 1's achieved values (5 coils/hp: 130 m per half period, kappa 1.57 /m, d_cc 0.8 m, d_cs 1.38 m)
  scaled by a/1.3: at Jorge's a = 0.12498 m, kappa 16.33 /m, d_cc 0.0769 m, d_pc 0.1327 m, and the same length
  problem (130 m x f over 12 coils = 1.04 m; Stellaris' per-coil 26 m x f = 2.50 m). Against the poster's `qi_jorge2022.json` (retired; L 2.9495, kappa 13.594, d_cc 0.04, d_pc 0.1106)
  the change is mainly d_cc 0.04 -> 0.059 m (+48%). Confirm the file with the user before use; results are not
  expected to match the poster's; regressions are discussed with the user (section 0).
- **No published-coil reference (decided 2026-11-17).** The Jorge 2022 paper's coil figure shows 30 coils, and the
  authors' public data (`paper/jorge/reference/QI_NFP1_Jorge2022`, copied by the user, not committed) has no coil
  files; its two coil paths (REGCOIL cut into 20 coils per field period; a simsopt stage-2 tutorial with 12 unique
  coils, a soft length cost, a 0.1 m distance penalty and no curvature term) were switched off for the published run.
  So there is nothing to match. Instead:
  - **Bounds reasonable by eye**: before the first production run, render the starts and the R0 result against
    `gil_jorge_L40.json`, mainly the per-coil length (2.9 m) and coil-coil distance (0.059 m): coils of that length
    should wrap the plasma without slack loops, and the clearance should look like a real gap between neighbours at
    12 coils per half period. Show the renders to the user and confirm before running the chain.
    Starts: confirmed 2026-11-30 (user). R0: still to show after the first ladder rung.
  - **One bound set for every arm**: hinged, planar and free all run with `gil_jorge_L40.json` (and the same current
    band, distances, grids and maxiter), so the comparison is at equal bounds.

### 4.3 Settings
Common (from `chain.sh` BASE): `--vacuum --current-band 0.5 --maxiter 800 --cc-gap bounds --row-n 512
--cc-k 30000` (1025 nodes per coil, gap from `node_gap_estimate`; coil-coil starting k) `--pc-plasma-mn 48,96
--pc-plasma-sym half --pc-row-n 128` (hard minimum on the stellarator-symmetric half surface, 257 nodes per coil),
`--curv-grid linear --curv-n 300` (section 0). Objective eval grid `LinearGrid(M=25, N=25, NFP=1, sym)` as the poster:
51 toroidal planes around the whole one-period torus for 12 coils (see open item below). Dense-check B.n grid 96
(theta) x 113 (zeta).
- Hinged ladder: `--horizontal-hinges --hinge-zmax-rel 0.025 --fold-max F` for F = 10, 20, 30, 45, 60, each from
  the previous; from F20 on `--fold-sides-from <F10>/result.json`.
- Hinged C (one step from R0 = F60): `--hinge-tilt-max 20 --hinge-zmax-rel 0.025 --fold-max 60 --fold-sides-from
  <F10>/result.json --bn-max 0.02 --bn-max-grid 48,96 --jac-chunk 16`. On an 8 GB GPU
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.92`.
- Planar: as above plus the rows of 4.2. Free: FourierXYZ N 8 with the phase pin and speed bounds +-0.5.
- Trace: `trace_lines.py --ntransit 150 --offsets 0.02,0.04,...,0.20` (axis from the coils, surface fits M 16 N 16,
  residual tolerance 5e-3), then `experiments/s4_jorge/zoom_poincare.py --band 0.15:0.20:0.005` (600 transits) at the edge.
- Objective eval grid (decided 2026-11-19, user): keep 25 x 25 at NFP 1 (~2 toroidal nodes per coil; the poster ran it
  and its dense B.n agreed; the PointwiseBn cap grid is 48 x 96 and the dense check 96 x 113).

### 4.4 Starts
4 seeds per arm (seed rule changed 2026-11-19: perturbed shapes). Seed 1 = the poster's r/a 3.6 start
(`J_planar_r3.6.h5`, `J_arc90.h5`), so the poster's R0 lineage is seed 1. Seeds 2-4: seed 1's circles with an
in-plane low-mode shape change of 0.5 a (section 0 seeds row); hinged = two-face arcs fitted to them (`--rep arc --B 2
--M 5 --chord-angle 90`, flattened; lens starts broke L by 8-56% on Jorge, so arcs are fitted); free = FourierXYZ N 8
fitted to them. Each start unlinked, its margins logged (`score_<arm>.json`). Built by
`experiments/s4_jorge/build_starts.sh` into `inputs/starts/jorge/s<k>/`, added to `MANIFEST.sha256`.

### 4.5 Driver (written 2026-11-19)
`paper/experiments/s4_jorge/`: `build_starts.sh`, `render.sh`, `1_ladder.sh`, `2_C.sh` (tilt + 2% cap directly),
`3_controls.sh` (planar and free per seed, then the summary), `4_trace.sh`. The poster's A3, 4% step and P cap ladder
are dropped (`jorge/chain.sh` removed; in git history).

### 4.6 Metrics and acceptance
Per arm: best-of-4 mean and max B.n with the spread, margins; recovery `R = log(planar/hinged) / log(planar/free)`
as in section 3. Every run KKT, feasible on the dense check, unlinked, rendered; >= 3 converged seeds per arm. The
best hinged run's zoomed trace nested to the plasma edge (poster: to offset ~0.18 m). Poster references: R0
1.41e-2 / 17.5%, C_bn002 5.30e-3 / 2.3%, planar P0c 3.34e-2 / 22.4%; the poster has no free-coil reference on Jorge.

---

## Optional experiments (run only if time allows, after everything above)

- **O1. Planar-coil single stage from design F** (poster "fair test 2", on D: planar k6 B.n 8.6e-3 vs E 1.41e-3, QS
  2-4x worse). Answers "what if the plasma were reshaped for planar coils?". Same single-stage settings as F's (section
  2) minus hinge and fold terms, from the planar arm's best coils of section 3. Not yet specified further.
