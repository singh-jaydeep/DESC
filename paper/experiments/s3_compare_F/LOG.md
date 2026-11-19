# s3_compare_F launch log

Rows are appended by `common.sh`; notes in between by hand.

| start | end | step | exit |
|---|---|---|---|

**2026-11-19, prototype on the poster's design F** (`inputs/references/designF/eq.h5`, scratch starts; dry builds,
`DRY=1 EQ=... STARTS=... run.sh hinged`), to settle the hinged start before the rebuilt F exists:

| hinged start (circles r/a 3.2-3.5) | hinge move at the z = 0 snap | start margins (value / bound) |
|---|---|---|
| arcs fitted inboard-outboard (`--chord-angle 90`) | 0.124 m (~1 a) | d_pc 0.68-0.97 (FAILS), kappa 0.71-0.77, d_cc 1.6-1.9 |
| arcs with hinges at the z = 0 crossings (`z0_hinges.py`, r/a 3.4) | 3e-8 m | d_pc 1.31, d_cc 2.37, kappa 1.38 (FAILS: M 5 fit of the unevenly split circle) |

Chosen (Claude): z = 0 crossings, the builder's default. A curvature excess from the fit is a local shape change
for the optimizer; a d_pc excess moves whole coils. No lens builder (`make_z0_start.py`) needed. To revisit if the
hinged arm stalls on curvature.
