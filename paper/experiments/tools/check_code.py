"""Make or check each experiment's code/ folder: links into tools/ for what it uses.

    python paper/experiments/tools/check_code.py          check (exit 1 on a missing,
                                                          stale or extra link)
    python paper/experiments/tools/check_code.py --fix    (re)make the links

What an experiment uses = every `$CODE/<path>` in its *.sh, plus the tool behind every
common.sh helper it calls (make_start, render, flatten, perturb_planar, score_start),
plus lib/ (imported by every tool). Links are relative (code/x -> ../../tools/x), so
they survive a move of the repository; cloud/app.py remakes them in each container.
"""

import glob
import os
import re
import sys

TOOLS = os.path.dirname(os.path.realpath(__file__))
EXPS = os.path.dirname(TOOLS)
HELPERS = {
    "make_start": "poster/make_start.py",
    "render": "poster/view.py",
    "flatten": "flatten_coils.py",
    "perturb_planar": "perturb_coils.py",
    "score_start": "score_coils.py",
}
# a code/ name -> its place in tools/ (when not the same path)
WHERE = {
    "flatten_coils.py": "lib/flatten_coils.py",
    "make_metrics.py": "metrics/make_metrics.py",
}


def needed(exp):
    """The code/ names the experiment's drivers use."""
    out = {"lib"}
    for f in glob.glob(os.path.join(exp, "*.sh")):
        s = open(f).read()
        for m in re.findall(r"\$CODE/([A-Za-z0-9_./-]+)", s):
            out.add(m.split("/")[0] if "/" in m else m)
        for fn, tool in HELPERS.items():
            if re.search(rf"(^|[\s;&|(]){fn}\s", s, re.M):
                out.add(tool.split("/")[0] if "/" in tool else tool)
    return out


def main(fix):
    """Check (or with fix, make) every experiment's links."""
    bad = 0
    for exp in sorted(glob.glob(os.path.join(EXPS, "s[0-9]*_*"))):
        code = os.path.join(exp, "code")
        want = needed(exp)
        have = set(os.listdir(code)) if os.path.isdir(code) else set()
        name = os.path.basename(exp)
        for n in sorted(want):
            target = os.path.join(TOOLS, WHERE.get(n, n))
            if not os.path.exists(target):
                print(f"{name}: {n}: no such tool ({target})")
                bad += 1
                continue
            link = os.path.join(code, n)
            rel = os.path.relpath(target, code)
            ok = os.path.islink(link) and os.readlink(link) == rel
            if not ok:
                if fix:
                    os.makedirs(code, exist_ok=True)
                    if os.path.lexists(link):
                        os.remove(link)
                    os.symlink(rel, link)
                    print(f"{name}: linked code/{n} -> {rel}")
                else:
                    print(f"{name}: code/{n} missing or stale")
                    bad += 1
        for n in sorted(have - want):
            if fix:
                os.remove(os.path.join(code, n))
                print(f"{name}: removed unused code/{n}")
            else:
                print(f"{name}: code/{n} is not used by any driver")
                bad += 1
        if not fix:
            print(f"{name}: code/ = {', '.join(sorted(want))}")
    sys.exit(1 if bad and not fix else 0)


if __name__ == "__main__":
    main("--fix" in sys.argv)
