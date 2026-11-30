# s2_designs: the two QA designs, B and F, rebuilt through one pipeline

Spec: `paper/experiments/EXPERIMENTS.md` section 2 (it governs; this folder only runs it). Status: **RUNNING** (step 3 on Modal; see the board).
Bounds for every stage: `paper/experiments/inputs/bounds/gil_qa_a0p12.json` (Gil's QA set at a = 0.12 m; confirmed with the
user 2026-11-19).

## Steps (one driver each, run from anywhere; each takes the design B or F)

| step | driver | what | device | input -> output |
|---|---|---|---|---|
| 1 | `1_near_axis.sh D` | near-axis state under the paper bounds: **first order, cold start** (decided 2026-11-19); `ORDER=2` = fallback, the saved second-order state continued | CPU, min | -> `runs/D/1_near_axis/` (`_o2/` for the fallback) |
| 2 | `2_fb12.sh D` | pyQSC -> DESC -> free boundary, basis 12, shells 2-8, repair; flatten coils. **Gate** before step 3 (EXPERIMENTS.md 2.1): nested, iota window, A, QS reported to the user | GPU | -> `runs/D/2_fb12/` (`eq_fb.h5`, `coils_flat.h5`); `NA_STEP=1_near_axis_o2` -> `2_fb12_o2/` |
| 2b | `2b_gate_trace.sh D` | gate: field lines of the step-2 coils, surface fit per line (nested?), zoomed plot; `ZOOM=0` skips the zoom | GPU, 10 min | -> `runs/D/2b_gate_trace/` |
| 2c | `2c_final_repair.sh D` | gate: repair the last shell's boundary angle, re-score (gate scores only) | GPU, min | -> `runs/D/2c_final_repair/` |
| 3 | `3_single_stage.sh D [VARIANT] [flags]` | single stage k = 1..6 at basis 12; QS-vs-B.n variants side by side; `FB_EQ=eq_fb_k4.h5 ... F from_k4` starts from shell 4 (F, gate 2026-11-30) | Modal A100, ~1 h | -> `runs/D/3_single_stage/VARIANT/` (`eq_k6.h5`, `coils_k6.h5`) |
| 4 | `4_polish.sh D [VARIANT]` | stage-2 polish, hard bounds, best of 3 starts | GPU | -> `runs/RUNG/4_polish/{jac,ones,pert}/` |
| 5 | `5_fb14.sh RUNG START` | final free boundary at basis 14 with the chosen polish | GPU, 1.5-2.5 h | -> `runs/RUNG/5_fb14/` |
| 6 | `6_metrics.sh RUNG START` | metrics, figures, dense trace | GPU | -> `runs/RUNG/6_metrics/` (`METRICS.md`) |

RUNG is `B`, or for F the fold-cap rung `F60` (full pipeline), then optionally `F45`, `F30` (2.2.2): a stage-2
polish at the tighter cap from the previous rung's coils on F60's final equilibrium, e.g.
`FOLD=45 FROM=runs/F60/4_polish/<best>/result.h5 EQ=runs/F60/5_fb14/eq_fb.h5 bash 4_polish.sh F`
(paths absolute or relative to where you run it),
then steps 5-6 with RUNG F45.

## Where things are

```
runs/
  B/  1_near_axis/  2_fb12/  2b_gate_trace/  2c_final_repair/  3_single_stage/<variant>/  4_polish/<start>/  5_fb14/  6_metrics/
      (1_near_axis_o2/  2_fb12_o2/: the second-order fallback, only if the first-order gate fails)
  F/  1_near_axis/  2_fb12/  2b_gate_trace/  2c_final_repair/  3_single_stage/{base,from_k4}/
  F60/ 4_polish/<start>/  5_fb14/  6_metrics/          (F45/, F30/ the same, if run)
LOG.md       every launch (start, end, step, exit code) plus the notes on what was chosen and why
findings.md  the summary: per design and rung, QS L2 at 4 radii, B.n (metrics i and ii), iota, A, eps_eff, margins,
             next to the poster's; the QS-vs-B.n trade-off taken (2.2.7)
```

Every step folder has `launch.txt` (date, commit, dirty files, exact command), `stdout.log`, and `DONE` when it
exited 0 (a rerun skips DONE steps; delete DONE to redo). `.h5`/`.npy` are not in git; everything else is.

## To-dos before the later steps

- Step 3 on Modal (decided 2026-11-19): `modal run --detach paper/experiments/cloud/app.py --jobs s2_ss_F` (or
  `s2_ss_B`) after steps 1-2 ran locally; then `python paper/experiments/cloud/harvest.py s2_designs`.
- Step 4: three starts `jac`, `ones`, `pert` (1 mm perturbation, `code/perturb_coils.py`).
