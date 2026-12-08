# Handoff: s4_jorge (Jorge 2022 QI, stage 2), 2026-11-30

> **SUPERSEDED 2026-12-08 (user):** Jorge now runs as the faces sweep from s1 (`s1_faces/run_sweep.sh JORGE`,
> EXPERIMENTS.md section 4). This handoff's ladder / C step / controls are not run. What stays in s4: level hinges +
> 2% cap from the best arc2 run, and the edge trace (EXPERIMENTS.md 4.4). Kept below as provenance.

**Mission.** On Jorge et al.'s 2022 one-period QI (vacuum, NFP 1, 12 coils per half period), compare hinged coils
(fold ladder, then the C step: tilt <= 20 deg and a pointwise |B.n|/|B| <= 2% cap) with planar and free controls,
4 seeds each, at Gil's QH bounds (`gil_jorge_L40.json`, per-coil length 2.9 m). Spec: `EXPERIMENTS.md` section 4.
Independent of s2 and s3: **can start now.** Read the board's "For the agents" section first.

**Bounds rounded (2026-11-30)**: every bounds file now holds nice values (nearest 2 significant figures; `inputs/README.md`). `PROBLEMS.md` here was built from the unrounded values: **redo the dry builds and `problems.py` before confirming settings with the user.** The starts were scored and checked by eye against the unrounded values (L 2.9407 -> 2.9, kappa 13.6 -> 14, d_cc 0.0588 -> 0.059, d_pc 0.1103 -> 0.11).

## State

- Seeds built (s1 = the poster's r/a 3.6 starts, s2-s4 in-plane 0.5 a perturbations), all unlinked; figures in
  `starts_figs/`; **starts confirmed by eye by the user (2026-11-30)**.
- 32/32 dry builds clean (`PROBLEMS.md`); objective grid 25 x 25 kept (decided 2026-11-19).
- Shared settings of every run: `common_jorge.sh` (commented argument list).

## Next, in order

1. **The hinged fold ladder** (F10 -> 20 -> 30 -> 45 -> 60 per seed; 20 stage-2 runs; F60 = R0):
   `DRY=1` check as usual, confirm with the user, then `bash paper/experiments/s4_jorge/1_ladder.sh`
   (`SEEDS="1"` for a first seed alone is a good start).
2. **R0 renders**: `bash render.sh R0`, **show the user** (second bounds-by-eye check, EXPERIMENTS.md 4.2).
3. **C**: `bash 2_C.sh` (4 runs; the pointwise cap needs `XLA_PYTHON_CLIENT_MEM_FRACTION 0.92` on an 8 GB GPU:
   `common_jorge.sh` sets it; on an A100 it is moot).
4. **Controls**: `bash 3_controls.sh` (planar with plasma-coil rows, pre-approved; free with the hard minimum;
   8 runs), which writes `runs/summary.json`.
5. `bash render.sh final`, look, then `bash 4_trace.sh` (trace + zoomed edge of the best C).
6. Report: best of 4 per arm, spread, recovery R, the hinged 2% max, nested surfaces.

No Modal jobs exist for s4: add them to `cloud/jobs.py` (one per seed and step; the ladder is sequential within a
seed), or use the cluster.

## References (comparison, not target)

Poster: R0 1.41e-2 mean / 17.5% max; C_bn002 5.30e-3 / 2.3%; planar 3.34e-2 / 22.4%; no free-coil reference; no
published coils (the authors' data in `reference/`, untracked, has none).

## Deliverables

`findings.md`: arm table, R, the C cap result, traces, renders looked at.
