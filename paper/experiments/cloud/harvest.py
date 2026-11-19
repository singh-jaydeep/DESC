"""Pull a section's cloud outputs from the Volume into <section>/runs/ and verify them.

    python paper/experiments/cloud/harvest.py s2_designs [s1_faces ...]      (modal CLI
        + token)

Downloads /<section>/ from the Volume into a staging folder
(paper/experiments/cloud/_harvest/, ignored by git), then copies every file into
paper/experiments/<section>/runs/ that is new or differs (a local file that differs is
kept as <file>.local first, and reported). LOG_cloud.md rows not yet in the section's
LOG.md are appended to it. Checks that every .h5 opens; prints the step folders with and
without DONE. Nothing on the Volume is deleted.
"""

import filecmp
import glob
import os
import shutil
import subprocess
import sys

import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
EXPS = os.path.dirname(HERE)
VOLUME = os.environ.get("PAPER_VOLUME", "paper-experiments")
STAGE = os.path.join(HERE, "_harvest")

for sec in sys.argv[1:]:
    os.makedirs(STAGE, exist_ok=True)
    subprocess.run(
        ["modal", "volume", "get", "--force", VOLUME, sec, STAGE], check=True
    )
    src, dst = os.path.join(STAGE, sec), os.path.join(EXPS, sec, "runs")
    new, changed, bad = 0, [], []
    for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):
        if os.path.isdir(f) or os.path.basename(f) == "LOG_cloud.md":
            continue
        rel = os.path.relpath(f, src)
        g = os.path.join(dst, rel)
        if f.endswith(".h5") and not os.path.basename(f).startswith("tmp_"):
            try:
                with h5py.File(f, "r") as h:
                    len(h.keys())
            except Exception as e:  # noqa: BLE001
                bad.append((rel, repr(e)))
        if os.path.exists(g):
            if filecmp.cmp(f, g, shallow=False):
                continue
            shutil.copy2(g, g + ".local")
            changed.append(rel)
        os.makedirs(os.path.dirname(g), exist_ok=True)
        shutil.copy2(f, g)
        new += 1
    log_c, log = os.path.join(src, "LOG_cloud.md"), os.path.join(EXPS, sec, "LOG.md")
    if os.path.exists(log_c):
        have = set(open(log).read().splitlines())
        rows = [r for r in open(log_c).read().splitlines() if r and r not in have]
        if rows:
            open(log, "a").write(
                "\n".join(r.rstrip(" |") + " (cloud) |" for r in rows) + "\n"
            )
    steps = {
        os.path.dirname(p)
        for p in glob.glob(os.path.join(dst, "**", "launch.txt"), recursive=True)
    }
    done = {s for s in steps if os.path.exists(os.path.join(s, "DONE"))}
    print(
        f"{sec}: {new} files copied, {len(changed)} local files replaced "
        f"(kept as .local): {changed[:10]}"
    )
    print(
        f"   steps: {len(done)} DONE, {len(steps) - len(done)} not done: "
        f"{sorted(os.path.relpath(s, dst) for s in steps - done)[:20]}"
    )
    print("   " + ("all .h5 readable" if not bad else f"UNREADABLE: {bad}"))
