# s3_compare_F: planar vs hinged vs free coils on design F

Spec: `paper/EXPERIMENTS.md` section 3 (it governs). Status: **set up, waiting for s2** (needs F60's final
equilibrium, `../s2_designs/runs/F60/5_fb14/eq_fb.h5`).

Claim: how much of the free coils' B.n the hinged coils recover against planar coils, at equal bounds
(`gil_qa_a0p12.json`) on one equilibrium. Poster reference on E: planar 1.98e-2, hinged 5.9e-5, free 3.1e-5, R = 0.89.

## Files, in the order they run

| file | what |
|---|---|
| `build_starts.sh` | 4 cold seeds per arm on F60's equilibrium (s1 circles r/a 3.4; s2-s4 in-plane 0.5 a perturbations of them) -> `inputs/starts/compare_F_rebuilt/s<k>/{planar,free,hinged}.h5` |
| `run.sh` | stage 2 for each arm and seed (identical settings apart from the coil class), then `../arm_summary.py` |
| `trace.sh` | field-line trace of each arm's best run |
| `LOG.md`, `findings.md` | launches and decisions; the result |

## Where things are

```
inputs/starts/compare_F_rebuilt/s<k>/   planar.h5 free.h5 hinged.h5 (+ .json dense checks, .log, eq.sha256)
runs/<arm>/s<k>/                        arm = planar | hinged | free; stage2.py records + launch.txt, DONE
runs/<arm>/trace_s<k>/                  trace of the best seed
runs/summary.json
```

## Open before launch

- Hinged starts: built with both hinges on z = 0 (each coil's z = 0 crossings, `../z0_hinges.py`), so the
  `--fix-hinge-z 0` snap moves nothing; on the poster's F they start on curvature (1.38 of the bound, the M 5 fit
  of a tilted circle split unevenly) rather than d_pc (LOG.md). No lens builder needed.
- Trace offsets (not in the spec): proposal 0.01-0.15 m outboard from the axis.
- Design point (F60's own coils on this equilibrium): reported from s2, not run here.
