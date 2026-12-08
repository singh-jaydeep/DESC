"""Run experiment drivers on Modal GPUs, writing straight to a persistent Volume.

Usage (from the repository root):

    modal run --detach paper/experiments/cloud/app.py --jobs s2_ss_F
    modal run --detach paper/experiments/cloud/app.py --jobs s1_QA_arc4
    modal run paper/experiments/cloud/app.py --list
    python paper/experiments/cloud/app.py --local s1_smoke
    python paper/experiments/cloud/harvest.py s2_designs

--jobs takes job names or groups (jobs.py; a group runs one container per job, in
parallel; --detach keeps them running when the laptop sleeps). --local runs the same
wrapper here without Modal, to test the plumbing. harvest.py pulls a section's results
into <section>/runs/.

A job is one section's driver command, run unchanged (e.g. `bash
paper/experiments/s2_designs/3_single_stage.sh F`). Ported from the poster's
coil_sandbox/from_axis/cloud/app.py (js/qa-poster). The wrapper guarantees, on Modal or
locally:

- the driver's outputs go to the Volume, /vol/<section>/ (RUNS_ROOT: the same layout
  as <section>/runs/), and its launch rows to /vol/<section>/LOG_cloud.md (harvest.py
  merges them into the section's LOG.md);
- before the job, the section's runs/ as shipped in the image are copied into the
  Volume without overwriting anything there, so a cloud step finds the earlier steps'
  outputs (e.g. s2 step 3 needs 2_fb12/);
- the job's output goes to /vol/_jobs/<job>/run.log; a heartbeat file is touched and the
  Volume committed every 2 min and at exit, so a killed container loses at most ~2 min;
- the drivers skip finished steps (DONE), so a retried or re-submitted job continues
  where it stopped; a failed job raises, and Modal retries it (twice);
- /vol/_jobs/<job>/meta.json records the shipped code's git commit and uncommitted
  files, the GPU and every attempt; each step's launch.txt carries the same commit
  (COMMIT, DIRTY and WHERE in the environment).

The image holds a COPY of desc/ and paper/experiments/ (tools, inputs, drivers and
each section's runs/;
not the dry builds, figures, *.npz or the Jorge reference data: SKIP), taken when
`modal run` is invoked: commit first.
"""

import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
try:
    from jobs import GROUPS, JOBS  # noqa: E402
except ImportError:  # inside the container the job dict arrives as an argument
    GROUPS, JOBS = {}, {}

VOLUME = os.environ.get("PAPER_VOLUME", "paper-experiments")
GPU = os.environ.get("PAPER_GPU", "A100-40GB")
REMOTE_REPO, REMOTE_ROOT = "/repo", "/vol"


def git_state():
    """Commit and uncommitted tracked files under desc/ and paper/."""
    try:
        h = subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            [
                "git",
                "-C",
                REPO,
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                "desc",
                "paper",
            ],
            text=True,
        ).strip()
        return dict(commit=h, dirty=dirty.splitlines()[:40])
    except Exception as e:  # noqa: BLE001
        return dict(commit=None, dirty=[], error=repr(e))


def seed_runs(src, dst):
    """Copy src/ into dst/ without overwriting, skipping the dry builds (runs/_dry)."""
    import shutil

    for d, dirs, files in os.walk(src):
        dirs[:] = [x for x in dirs if x != "_dry"]
        out = os.path.join(dst, os.path.relpath(d, src))
        os.makedirs(out, exist_ok=True)
        for f in files:
            if not os.path.exists(os.path.join(out, f)):
                shutil.copy2(os.path.join(d, f), os.path.join(out, f))


def run_job(job, root, repo, git=None, volume=None):
    """Run one job (a dict from jobs.py) with its outputs under `root`."""
    git = git or {}
    sec = job["section"]
    jdir = os.path.join(root, "_jobs", job["name"])
    sroot = os.path.join(root, sec)
    os.makedirs(jdir, exist_ok=True)
    os.makedirs(sroot, exist_ok=True)
    # seed the Volume with the shipped runs/ of the section (no overwrite)
    shipped = os.path.join(repo, "paper", "experiments", sec, "runs")
    if os.path.isdir(shipped):
        seed_runs(shipped, sroot)
    meta_f = os.path.join(jdir, "meta.json")
    meta = (
        json.load(open(meta_f))
        if os.path.exists(meta_f)
        else dict(name=job["name"], attempts=[])
    )
    gpu = subprocess.run(
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
        shell=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    att = dict(
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
        commit=git.get("commit"),
        dirty=git.get("dirty"),
        gpu=gpu,
    )
    meta["attempts"].append(att)
    meta["job"] = job

    def save_meta():
        json.dump(meta, open(meta_f + ".tmp", "w"), indent=1)
        os.replace(meta_f + ".tmp", meta_f)

    save_meta()
    stop = threading.Event()

    def keeper():  # heartbeat + Volume commit
        while not stop.wait(120):
            open(os.path.join(jdir, "heartbeat"), "w").write(time.strftime("%F %T\n"))
            if volume is not None:
                try:
                    volume.commit()
                except Exception as e:  # noqa: BLE001
                    print(f"[keeper] commit failed: {e!r}", flush=True)

    threading.Thread(target=keeper, daemon=True).start()
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        RUNS_ROOT=sroot,
        LOGFILE=os.path.join(sroot, "LOG_cloud.md"),
        COMMIT=str(git.get("commit")),
        DIRTY=" ".join(git.get("dirty") or []) or "-",
        WHERE=("modal:" + gpu) if volume is not None else "local-wrapper",
        NO_CAP="1" if volume is not None else os.environ.get("NO_CAP", "0"),
        **job.get("env", {}),
    )
    # each experiment's code/ links into tools/ (remade here: the upload may drop links)
    subprocess.run(
        [sys.executable, "paper/experiments/tools/check_code.py", "--fix"],
        cwd=repo,
        capture_output=True,
    )
    t = time.time()
    try:
        with open(os.path.join(jdir, "run.log"), "a") as lf:
            lf.write(
                f"\n===== attempt {len(meta['attempts'])} {att['started']} "
                f"commit {git.get('commit')} gpu {gpu}\n$ {job['cmd']}\n"
            )
            lf.flush()
            rc = subprocess.run(
                ["bash", "-c", job["cmd"]],
                cwd=repo,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            ).returncode
        att.update(
            rc=rc,
            minutes=round((time.time() - t) / 60, 1),
            finished=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        if rc == 0:
            open(os.path.join(jdir, "DONE"), "w").write(att["finished"] + "\n")
    finally:
        stop.set()
        save_meta()
        if volume is not None:
            volume.commit()
    if rc != 0:
        raise RuntimeError(
            f"job {job['name']} failed (rc {rc}); see _jobs/{job['name']}/run.log"
        )
    return dict(name=job["name"], minutes=att["minutes"])


def expand(names):
    """Job names from a comma list of jobs and groups."""
    out = []
    for n in names.split(","):
        out += GROUPS[n] if n in GROUPS else [n]
    missing = [n for n in out if n not in JOBS]
    if missing:
        raise SystemExit(f"unknown job(s) {missing}; --list shows the names")
    return out


def listing():
    """Print the groups and jobs."""
    for g, members in GROUPS.items():
        more = " ..." if len(members) > 6 else ""
        print(f"group {g} ({len(members)}): {', '.join(members[:6])}{more}")
    for n, j in JOBS.items():
        print(f"  {n:34s} {j['what']}")


try:
    import modal
except ImportError:  # local mode works without it
    modal = None

if modal is not None:
    app = modal.App("paper-experiments")
    vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
    SKIP = [
        "**/__pycache__/**",
        "**/*.pyc",
        "**/runs/_dry/**",
        "**/starts_figs/**",
        "**/*.png",
        "**/*.html",
        "**/*.npz",
        "s4_jorge/reference/**",
        "cloud/_harvest/**",
        "cloud/_local/**",
    ]
    # CUDA devel base: jax-finufft has CPU-only wheels on PyPI, so it is compiled here
    # with nvcc (GPU nufft for the transport metrics; 2026-12-08). The build machine has
    # no GPU, so the architectures are named: 80 = A100, 90 = H100.
    reqs = os.path.join(HERE, "requirements.txt")
    # read locally only: the container re-imports this file without requirements.txt
    finufft = (
        [r for r in open(reqs).read().split() if r.startswith("jax-finufft==")]
        if os.path.exists(reqs)
        else []
    )
    image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12"
        )
        .apt_install(
            "git", "libtk8.6", "build-essential"
        )  # desc/plotting.py imports tkinter (free_boundary.py)
        .env({"MPLBACKEND": "Agg", "XLA_FLAGS": "--xla_gpu_autotune_level=0"})
        .pip_install_from_requirements(reqs)  # jax-finufft from the CPU wheel first
        .env(
            {
                # add_python sets CC=clang, which this base image does not have
                "CC": "gcc",
                "CXX": "g++",
                "CUDAHOSTCXX": "g++",
                "CMAKE_ARGS": "-DJAX_FINUFFT_USE_CUDA=ON "
                "-DCMAKE_CUDA_ARCHITECTURES=80;90 "
                "-DFINUFFT_ARCH_FLAGS=-march=x86-64-v3",
            }
        )
        .run_commands(
            "pip install --force-reinstall --no-deps --no-binary jax-finufft "
            + " ".join(finufft),
            # fail the image build if the GPU extension is missing
            "python -c 'import jax_finufft.jax_finufft_gpu'",
        )
        .add_local_dir(
            os.path.join(REPO, "desc"),
            f"{REMOTE_REPO}/desc",
            ignore=["**/__pycache__/**"],
        )
        .add_local_dir(
            os.path.join(REPO, "paper", "experiments"),
            f"{REMOTE_REPO}/paper/experiments",
            ignore=SKIP,
        )
    )

    @app.function(
        image=image,
        gpu=GPU,
        volumes={REMOTE_ROOT: vol},
        timeout=24 * 3600,
        cpu=8,
        memory=32768,
        retries=modal.Retries(max_retries=2, initial_delay=30.0),
    )
    def remote(job: dict, git: dict):
        """One job in one container."""
        return run_job(job, REMOTE_ROOT, REMOTE_REPO, git=git, volume=vol)

    @app.local_entrypoint()
    def main(jobs: str = "", list: bool = False):  # noqa: A002
        """Submit jobs (detached with modal run --detach)."""
        if list or not jobs:
            listing()
            return
        g = git_state()
        if g.get("dirty"):
            print(
                "WARNING: uncommitted changes are being shipped:\n  "
                + "\n  ".join(g["dirty"])
            )
        names = expand(jobs)
        calls = [(n, remote.spawn(JOBS[n] | {"name": n}, g)) for n in names]
        for n, c in calls:
            print(f"submitted {n}: call {c.object_id} (volume {VOLUME}, gpu {GPU})")
        print(
            f"follow: modal volume get {VOLUME} _jobs/<job>/run.log -  |  "
            "harvest: python paper/experiments/cloud/harvest.py <section>"
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="local mode: the same wrapper without Modal"
    )
    ap.add_argument("--local", default=None)
    ap.add_argument("--root", default=os.path.join(HERE, "_local"))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.local:
        listing()
        raise SystemExit(0)
    for n in expand(a.local):
        print(
            run_job(
                JOBS[n] | {"name": n}, os.path.abspath(a.root), REPO, git=git_state()
            )
        )
