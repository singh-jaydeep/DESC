# s4_jorge: Jorge 2022 QI stage 2 (hinged C at a 2% cap; planar and free controls)

Spec: `paper/EXPERIMENTS.md` section 4 (it governs). Status: **set up, not started**. Independent of s2/s3.

Equilibrium `inputs/equilibria/jorge_vac.h5` (one-period QI, vacuum, NFP 1), 12 unique coils per half period,
bounds `inputs/bounds/gil_jorge_L40.json` (Gil's QH set at DESC's a, per-coil length 2.94 m: the stated
exception). Shared settings of every run: `common_jorge.sh`.

## Files, in the order they run

| file | what | output |
|---|---|---|
| `build_starts.sh` | 4 seeds x {planar, hinged, free}: s1 = the poster's r/a 3.6 starts, s2-s4 in-plane 0.5 a perturbations | `inputs/starts/jorge/s<k>/` |
| `render.sh starts` | 3D renders of the starts against the bounds: **show the user, confirm the bounds by eye** | `runs/renders/starts.html` |
| `1_ladder.sh` | hinged: level hinges, fold cap 10 -> 20 -> 30 -> 45 -> 60 per seed (F60 = R0) | `runs/hinged/s<k>/F10..F60/` |
| `render.sh R0` | renders of R0: second bounds-by-eye check, before going on | `runs/renders/R0.html` |
| `2_C.sh` | hinged C: tilt <= 20 deg + pointwise B.n cap 2%, one step from R0 | `runs/hinged/s<k>/C/` |
| `3_controls.sh` | planar (plasma-coil rows, pre-approved) and free, uncapped; then `../arm_summary.py` | `runs/{planar,free}/s<k>/`, `runs/summary.json` |
| `render.sh final` | renders of every final result (tidy check) | `runs/renders/final.html` |
| `4_trace.sh` | trace + zoomed edge sections of the best hinged C | `runs/hinged/trace_s<k>/` |
| `zoom_poincare.py` | the zoomed-section tool (moved here from `paper/jorge/`) | |

`SEEDS="1 3"` restricts any step to some seeds. Each run folder: `launch.txt`, `stdout.log`, `DONE`, and the
stage2.py records (`cmd.txt`, `run.log`, `outer.json`, `result.json`, `result.h5`).

## Poster references (comparison, not target)

R0 1.41e-2 / 17.5%; C_bn002 5.30e-3 / 2.3%; planar P0c 3.34e-2 / 22.4%; no free-coil reference. No published-coil
reference either (4.2): the authors' data in `paper/jorge/reference/` (copied by the user, untracked) has no coil
files.

## Open

- Objective eval grid: 25 x 25 at NFP 1 (~2 toroidal nodes per coil) kept as the poster's, unless the user prefers
  `--eval-mn 25,64` (4.3).
- Bounds by eye (starts and R0 renders) before the production chain.
