"""Cloud jobs: one section driver command each, run unchanged by app.py.

Names: s1_<CFG>_<class>_<cap>_s<seed> (one faces run), s2_ss_<D>[_<variant>] (a single
stage), s4_<step>. Groups: s1_QA, s1_QH, s1_JORGE (the whole sweep per configuration),
s1_<CFG>_<class> (one class, every cap and seed), s1_smoke (one quick QA run to test the
plumbing), s2_ss (B and F baselines), s2_gate (the step-2 gate checks), s2_polish
(step 4, B and F), s2_fb14 (step 5, B and F60), s2_metrics (step 6); smoke_dry: a
build-only plumbing test; smoke_nufft: jax-finufft on the GPU (the image's own build).
"""

JOBS, GROUPS = {}, {}


def job(name, section, cmd, what, env=None):
    """Register one job."""
    JOBS[name] = dict(section=section, cmd=cmd, what=what, env=env or {})
    return name


# ---- s1: faces sweep, one container per run (EXPERIMENTS.md 1.8) ----
CLASSES = ["planar1", "arc2", "arc3", "arc4", "arc5", "arc6", "arc7", "arc8", "modular"]
# JORGE (EXPERIMENTS.md 4, 2026-12-08): the cut-down matrix, caps nocap and 60
# (cap 60 on arc2/arc3 only since 2026-12-09: 32 runs)
SWEEP = {
    "QA": (CLASSES, ["nocap", "90", "60", "30"], range(4)),
    "QH": (CLASSES, ["nocap", "90", "60", "30"], range(8)),
    "JORGE": (
        ["planar1", "arc2", "arc3", "arc4", "arc6", "modular"],
        ["nocap", "60"],
        range(4),
    ),
}
for cfg, (classes, arc_caps, seeds) in SWEEP.items():
    GROUPS[f"s1_{cfg}"] = []
    for cls in classes:
        caps = arc_caps if cls.startswith("arc") else ["nocap"]
        if cfg == "JORGE" and cls in ("arc4", "arc6"):
            caps = ["nocap"]
        GROUPS[f"s1_{cfg}_{cls}"] = []
        for cap in caps:
            for k in seeds:
                n = job(
                    f"s1_{cfg}_{cls}_{cap}_s{k}",
                    "s1_faces",
                    f"CLASSES={cls} CAPS={cap} SEEDS={k} "
                    f"bash paper/experiments/s1_faces/run_sweep.sh {cfg}",
                    f"faces {cfg} {cls} cap {cap} seed {k}",
                )
                GROUPS[f"s1_{cfg}"].append(n)
                GROUPS[f"s1_{cfg}_{cls}"].append(n)
GROUPS["s1_smoke"] = ["s1_QA_arc4_nocap_s0"]

# ---- s2: single stage (needs runs/<D>/2_fb12, shipped or on the Volume) ----
for d in ("B", "F"):
    job(
        f"s2_ss_{d}",
        "s2_designs",
        f"bash paper/experiments/s2_designs/3_single_stage.sh {d}",
        f"design {d} single stage, baseline (step 3)",
    )
GROUPS["s2_ss"] = ["s2_ss_B", "s2_ss_F"]
job(
    "s2_ss_F_k4",
    "s2_designs",
    "FB_EQ=eq_fb_k4.h5 bash paper/experiments/s2_designs/3_single_stage.sh F from_k4",
    "design F single stage from free-boundary shell 4 (gate 2026-11-30)",
)
for d in ("B", "F"):
    job(
        f"s2_gate_{d}",
        "s2_designs",
        f"ZOOM=0 bash paper/experiments/s2_designs/2b_gate_trace.sh {d} && "
        f"bash paper/experiments/s2_designs/2c_final_repair.sh {d}",
        f"design {d} step-2 gate: field-line trace (surface fits), final repair, "
        "re-score",
    )
GROUPS["s2_gate"] = ["s2_gate_B", "s2_gate_F"]
# step 4: stage-2 polish, the three starts (jac, ones, pert) one after another per
# design; reads runs/<D>/3_single_stage/<variant>/{eq_k6,coils_k6}.h5 on the Volume
job(
    "s2_polish_B",
    "s2_designs",
    "bash paper/experiments/s2_designs/4_polish.sh B",
    "design B stage-2 polish (step 4), best of 3 starts",
)
job(
    "s2_polish_F",
    "s2_designs",
    "bash paper/experiments/s2_designs/4_polish.sh F from_k4",
    "design F, fold-60 rung, stage-2 polish (step 4) from the shell-4 single stage, "
    "best of 3 starts",
)
GROUPS["s2_polish"] = ["s2_polish_B", "s2_polish_F"]
# step 5: final free boundary at basis 14 with the jac polish (the three starts agreed;
# user 2026-12-08); reads runs/<D>/3_single_stage/<variant>/eq_k6.h5 and the polish
job(
    "s2_fb14_B",
    "s2_designs",
    "bash paper/experiments/s2_designs/5_fb14.sh B jac base",
    "design B final free boundary at basis 14 (step 5), jac polish coils",
)
job(
    "s2_fb14_F60",
    "s2_designs",
    "bash paper/experiments/s2_designs/5_fb14.sh F60 jac from_k4",
    "design F, fold-60 rung, final free boundary at basis 14 (step 5), "
    "jac polish coils",
)
GROUPS["s2_fb14"] = ["s2_fb14_B", "s2_fb14_F60"]
# step 6: the zoomed edge trace of the final coils (3b_trace.sh FINAL=...), then the
# metrics (eq, coils, dense trace, transport, figures)
for r, d, v in (("B", "B", "base"), ("F60", "F", "from_k4")):
    job(
        f"s2_metrics_{r}",
        "s2_designs",
        f"FINAL={r} POLISH=jac bash paper/experiments/s2_designs/3b_trace.sh {d} {v} "
        f"&& bash paper/experiments/s2_designs/6_metrics.sh {r} jac",
        f"design {r}: edge trace of the final coils, then step-6 metrics",
    )
GROUPS["s2_metrics"] = ["s2_metrics_B", "s2_metrics_F60"]

# ---- s1 test (2026-12-10, user): Jorge arc6/s0, plasma-coil grid
# 48,96 k 40000 vs 24,48 k 5000
job(
    "s1_test_jorge_pc",
    "s1_faces",
    "bash paper/experiments/s1_faces/runs/_tests_1210_pc/test_pc.sh",
    "test: Jorge arc6/s0, 25 its, pc grid 48,96 k 40000 vs 24,48 k 5000",
)

# ---- plumbing tests: build-only (DRY=1), minutes ----
job(
    "smoke_dry",
    "s1_faces",
    "DRY=1 CLASSES=arc4 CAPS=60 SEEDS=1 "
    "bash paper/experiments/s1_faces/run_sweep.sh QA",
    "plumbing test: one faces problem built and checked, no solve",
)
job(
    "smoke_nufft",
    "s1_faces",
    "python paper/experiments/cloud/check_nufft.py",
    "plumbing test: one nufft2 on the GPU vs the CPU (jax-finufft built with CUDA)",
)
