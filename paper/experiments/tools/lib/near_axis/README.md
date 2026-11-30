# lib/near_axis: the near-axis modules behind s2 step 1 and step 2

Joint optimization of a near-axis quasisymmetric target (axis, eta_bar, optionally second order) and two-face coils
fitted to its on-axis field and field gradient (after Giuliani et al., JCP 2022), then conversion to a DESC
equilibrium and a `PiecewisePlanarArcCoil` coilset. Ported from `coil_sandbox/from_axis/na` (js/qa-poster).

The scripts that use these modules are in `tools/` (s2 links them in `s2_designs/code/`):

| script | what |
|---|---|
| `run_na2.py` | the near-axis optimization: `lsq_composite` (secant) on axis + eta_bar + coils, CPU (s2 step 1) |
| `cont.py` | prints the `run_na2.py` command that continues a saved state with overrides (the ORDER=2 fallback) |
| `score_fb.py` | near-axis state -> DESC coils and equilibrium -> free-boundary shells, with boundary repair (s2 step 2) |

The modules here (imported, never run):

| file | what |
|---|---|
| `nae.py` | first-order near-axis QS field in JAX (sigma equation, B, grad B, helicity) |
| `nae2.py` | second order (port of pyQSC 0.1.3 `calculate_r2`, vacuum terms only); used only with `--order 2` |
| `folded.py` | the folded coil class (z = 0 or free hinges), full coilset by symmetry, polyline Biot-Savart (80 segments per arc) |
| `convert.py` | folded coils -> DESC `PiecewisePlanarArcCoil` (exact) |
| `pylib/qsc` | pyQSC 0.1.3, vendored (MIT; `pylib/qsc-0.1.3.dist-info`) |

Coil bounds in `run_na2.py` are penalty rows (`--wpen`), measured at the polyline nodes; on F that let the curves pass
1.2 cm closer than d_cc between nodes (s2 LOG, 2026-11-30). Step 3's dense rows restore it.

## What the paper uses (2026-11-19)

**First order first** (EXPERIMENTS.md 2.1 step 1): `s2_designs/1_near_axis.sh` runs `run_na2.py` with only
`--nfp --mode z0 --nc --order 1 --iota --axis0 --eta0 --seed --a --dpc --dcc --Lmax --kmax --emax --maxiter`.
Every other flag stays at its default, which switches it off:

| flags | what they add | used? |
|---|---|---|
| `--order 2`, `--w1`, `--w2`, `--wgg`, `--B2c0` | second-order QS (B20 rows, free B2c) and grad grad B matching | only in the fallback (`ORDER=2`, the saved states) |
| `--mode free`, `--hzmax`, `--wlevel`, `--tiltmax` | free hinge heights and their caps | no (the designs use z = 0) |
| `--wplanar`, `--zmax` | no-fold rows; axis height cap | no |
| `--wlen`, `--wbend` | length and bending regularizers | no (the saved states used 1e-3) |
| `--imax` (2.0), `--wpen` (100), `--K`/`--Kax` (5), `--nphi`/`--ntheta`, `--hessian` | current cap, penalty weight, resolution, solver | defaults |

Step 2 (`score_fb.py`) uses first-order information only (pyQSC from the axis and eta_bar). Not carried over (unused;
deleted 2026-11-30, in git history): `ncchain.py` (the poster's coil-count chain), `to_desc.py`, `test_nae.py`,
`refs/`.
