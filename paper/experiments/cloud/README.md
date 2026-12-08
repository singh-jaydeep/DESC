# cloud: run experiment drivers on Modal

Decided 2026-11-19 (user): Modal for the big pieces (the faces sweep, ~70 A100-h; the s2 single stage, which needs
an A100 40 GB). Everything else runs on the laptop. The drivers are the same either way; only where outputs land
differs.

| file | what |
|---|---|
| `app.py` | the Modal app: one container per job, the driver run unchanged, outputs straight onto the Volume `paper-experiments` (`/<section>/`, the same layout as `<section>/runs/`), committed every 2 min; `--local` runs the same wrapper here |
| `jobs.py` | the jobs and groups: `s1_<CFG>_<class>_<cap>_s<seed>` (one faces run), groups `s1_QA` (120), `s1_QH` (240), `s1_<CFG>_<class>`; `s2_ss_B`, `s2_ss_F`; `smoke_dry` (a build-only plumbing test) |
| `harvest.py` | pulls `/<section>/` from the Volume into `<section>/runs/` (a differing local file is kept as `.local`), merges the cloud launch rows into `LOG.md`, checks every `.h5` opens |
| `requirements.txt` | the image's packages, pinned to desc-env2 so cloud and laptop runs are comparable |

## Use

```bash
git commit ...                                                    # the image ships the working tree; commit first
modal run paper/experiments/cloud/app.py --list                   # jobs and groups
modal run --detach paper/experiments/cloud/app.py --jobs smoke_dry
modal volume get paper-experiments _jobs/smoke_dry/run.log -       # follow a job
python paper/experiments/cloud/harvest.py s1_faces                # results into s1_faces/runs/
```

Job records on the Volume: `/_jobs/<job>/{run.log, meta.json, heartbeat, DONE}` (meta.json: commit, uncommitted
files, GPU, every attempt). Each step folder's `launch.txt` says `where modal:<gpu>`.

A job of a later step needs the earlier steps' outputs: the image ships each section's `runs/` (not `runs/_dry/`)
and the wrapper copies it onto the Volume first without overwriting, so run step 2 locally, commit nothing more, and
submit step 3: it finds `runs/<D>/2_fb12/`.

## Smoke test (2026-11-20)

`modal run --detach paper/experiments/cloud/app.py --jobs smoke_dry` at commit 1a9f8aa95: image built (~5 min, first
time only), job on an A100-SXM4-40GB, 1.5 min, `DONE`. `harvest.py s1_faces` copied the step back
(`runs/_dry/QA/arc4/turn60/s1/`, `launch.txt`: `where modal:NVIDIA A100-SXM4-40GB`), every `.h5` readable. The cloud
build's start check equals the laptop's to every printed digit (bn 1.2056e-01, d_cc 1.4135, d_pc 1.0253).

## GPU nufft (2026-12-08)

PyPI has only CPU wheels of jax-finufft, so the image used to fall back to the CPU build. The transport metrics
(eps_eff, Gamma_c in `make_metrics.py`) then failed on the GPU with `MLIR translation rule for primitive 'nufft2' not
found for platform cuda` (s2 step 6). The image now starts from `nvidia/cuda:12.9.1-devel-ubuntu24.04` and compiles
jax-finufft with nvcc for sm 80 (A100) and 90 (H100), using gcc because `add_python` sets `CC=clang`. The build fails
if `jax_finufft.jax_finufft_gpu` is missing. The compile takes ~5 min the first time; Modal caches the image after
that. Check: `--jobs smoke_nufft` (`check_nufft.py`, one nufft2 on GPU vs CPU in double precision) at 4d5cafcf9 on an
A100-SXM4-40GB: max relative difference 2.54e-10, the same as the laptop.
