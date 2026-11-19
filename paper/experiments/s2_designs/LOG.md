# s2_designs launch log

Rows are appended by `common.sh` (`run_step`); notes in between are written by hand: what was looked at, what was
chosen and why.

| start | end | step | exit |
|---|---|---|---|

**2026-11-19, dry builds on the poster's design F** (prototype, `runs/_dry/`, before the rebuilt states exist):

- Polish (step 4, `EQ=... FROM=... DRY=1 4_polish.sh F`): the three starts build; the poster's F coils start at
  d_cc 0.68 and L 1.09 of `gil_qa_a0p12.json` (the near-axis continuation is what should fix that), and 57,703 of
  80,000 coil-coil slots are active at that start (inside k, 1.4x headroom; the rebuilt coils will differ).
- Single stage (step 3, `FROM_FB=... DRY=1 3_single_stage.sh F`): the plasma-coil rows' gap computed at build
  (`--pc-gap` unset, as the spec says) is a worst case from the boundary's peak curvature (51 /m on F) and the plasma
  cell size: 111.7 mm = 94% of d_pc on LinearGrid(40, 40) (every row reads violated; DESC warns), 20.9 mm (17.5%) on
  96 x 96, 11.2 mm (9.4%) on 128 x 128. Coil-coil gap 1.08 mm (1.8%), 12,768 of 40,000 slots active.
- How far off is a node minimum really? Poster B and F coils vs their boundaries, node minimum on LinearGrid(M, M)
  over the full torus against the dense check (256 x 1024): F 0.10 / 0.08 / 0.01 mm, B 0.23 / 0.08 / 0.00 mm at
  M = 32 / 64 / 128 (d_pc ~ 120 mm). The closest approach sits where the boundary curves gently, so the worst-case
  gap overstates the real error ~500x. Consequences: the polish's hard minimum on 32 x 32 is fine as specified; for
  the single stage the open choice is the gap (to the user, 2026-11-19).
- Decided (user, 2026-11-19): single stage with `--pc-gap 0.002` on 40 x 40 (the poster's setting), in
  `3_single_stage.sh` and EXPERIMENTS.md 2.3.
- Decided (user, 2026-11-19): **first-order near-axis first.** Step 1 is now a cold first-order start under the paper
  bounds with a minimal flag set (`1_near_axis.sh`); the saved second-order states are the fallback (`ORDER=2`),
  used only if the gate after step 2 fails (EXPERIMENTS.md 2.1). Step 2 already used first-order information only.
