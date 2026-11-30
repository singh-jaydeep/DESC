# inputs/: everything the experiments read that is not made by a driver

Pinned in `MANIFEST.sha256` (check: `cd paper/experiments/inputs && sha256sum -c MANIFEST.sha256`). Coil files are
DESC h5 (`desc.io.load`), every coilset a `CoilSet` (NFP, sym). Pruned to what the drivers and the spec use on
2026-11-30; the poster-era files that were here (RR-02 and sweep bounds, old r/a seeds, F/E/precise_QA comparison
starts, designs D and E) are in git history and in the poster worktree (`DESC2-poster/coil_sandbox/paper_min/inputs/`).

## Bounds (`bounds/`, absolute; per configuration, from Gil et al., PRE 114, 025202, decided 2026-11-19)

| file | L (m) | κ (1/m) | d_cc (m) | d_pc (m) | used by |
|---|---|---|---|---|---|
| `faces_precise_QA.json` | 5.2 | 12 | 0.085 | 0.17 | s1 on precise_QA (Gil's QA set, Sec. III A, at precise_QA's a) |
| `faces_precise_QH.json` | 2.9 | 14 | 0.059 | 0.11 | s1 on precise_QH (Gil's QH set, Sec. III B, scaled by a / 1.7 m) |
| `gil_qa_a0p12.json` | 3.6 | 17 | 0.06 | 0.12 | s2 designs B and F (every stage), s3 (Gil's QA set at a = 0.12 m) |
| `gil_jorge_L40.json` | 2.9 | 14 | 0.059 | 0.11 | s4 Jorge (Gil's QH set at a = 0.12498 m; per-coil length 40 m x f) |

Values rounded 2026-11-30 to the nearest 2-significant-figure number (the QA files keep d_pc = 2 d_cc); each
file's `_note` keeps the unrounded scaled values. Every change is within 3.1% (kappa loosened 2-3%; the rest under 1.4%).

Details and the scaling: `EXPERIMENTS.md` section 0 (bounds row) and 1.2 / 2.3 / 4.2.

## Starts (`starts/`)

| folder | experiment | what | built by |
|---|---|---|---|
| `faces/QA_s0/`, `faces/QH_s0/` | s1 | the base circles (4 per half period, r/a 3.2 QA / 2.5 QH, FourierPlanarCoil N 8) and every class fitted from them (`modular`, `arc2`..`arc8`, flattened): seed 0 of the sweep and the base of every perturbed seed | the poster's make_start (2026-11) |
| `faces_pert/<CFG>_s<k>/` | s1 | the sweep's seeds: QA k = 0..3, QH k = 0..7; per seed `planar1`, `modular`, `arc2`..`arc8`, `seed.json`, `score_<class>.json` | `s1_faces/build_starts.sh` |
| `jorge/s<k>/` | s4 | seeds 1-4: `planar`, `hinged`, `free`, `seed.json`, `score_<arm>.json` | `s4_jorge/build_starts.sh` |
| `jorge/J_planar_r3.6.h5`, `J_arc90.h5` | s4 | the poster's Jorge starts (12 coils, NFP 1; circles r/a 3.6 and the two-face arcs fitted to them): seed 1 | poster make_start |

s3's starts (`compare_F_rebuilt/`) are built after s2's F60 (`s3_compare_F/build_starts.sh`).

## Equilibria and near-axis states

| path | what |
|---|---|
| `equilibria/jorge_vac.h5` | Jorge 2022 one-period QI, vacuum, NFP 1 (s4) |
| `near_axis/li_qa2_iota0.30.{json,npz}` | B's saved second-order near-axis state (4 coils/hp, iota 0.30, z = 0): the ORDER=2 fallback of s2 step 1 |
| `near_axis/nc5_s3.{json,npz}` | F's saved second-order state (5 coils/hp, iota 0.42, every hinge on z = 0): the ORDER=2 fallback |

precise_QA and precise_QH come from `desc.examples` and are not copied.

## References (`references/`): the poster's designs, to compare the rebuilds against (s2)

`designB/`, `designF/`: each `eq.h5`, `coils.h5`, `bounds.json` (the poster's `from_axis/final/*/data`; poster bounds,
not the paper's).
