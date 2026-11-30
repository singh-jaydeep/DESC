"""Best-of-seeds per arm with the spread, and the recovery ratio (sections 3 and 4).

    python paper/experiments/tools/arm_summary.py OUT.json planar=RUNS/planar/s*
        hinged=RUNS/hinged/s*/C free=RUNS/free/s*

Each ARM=GLOB matches one run directory per seed (stage2.py's result.json: result.bn =
mean |B.n| / mean |B|, result.bn_max = max |B.n| / mean |B|, the dense check, B.n metric
(i) of EXPERIMENTS.md section 0). A run is accepted if it converged (gtol), is unlinked
and is within 1% of every bound. Per arm: runs, accepted, best mean B.n and its max, the
spread of the accepted means, the best directory. With planar, hinged and free all
present: R = log(planar/hinged) / log(planar/free) from the best values, and the plain
ratios. Prints a markdown table and writes OUT.json.
"""

import glob
import json
import math
import sys

TOL = 0.01


def accepted(r):
    """Converged, unlinked, within 1% of every bound."""
    m = r["margins"]
    return (
        r["solver"]["success"]
        and not r["result"]["linked"]
        and m.get("L", 0) <= 1 + TOL
        and m.get("kappa", 0) <= 1 + TOL
        and m.get("dcc", 2) >= 1 - TOL
        and m.get("dpc", 2) >= 1 - TOL
    )


out_f, specs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
out = {}
print(
    "| arm | runs | accepted | best mean B.n | its max B.n | accepted means "
    "| best run |"
)
print("|---|---|---|---|---|---|---|")
for arm, pat in specs:
    rs = {}
    for d in sorted(glob.glob(pat)):
        try:
            rs[d] = json.load(open(d + "/result.json"))
        except OSError:
            pass
    acc = {d: r for d, r in rs.items() if accepted(r)}
    if not acc:
        print(f"| {arm} | {len(rs)} | 0 | - | - | - | - |")
        continue
    best = min(acc, key=lambda d: acc[d]["result"]["bn"])
    bns = sorted(r["result"]["bn"] for r in acc.values())
    out[arm] = dict(
        best=best,
        bn=bns[0],
        bn_max=acc[best]["result"]["bn_max"],
        bn_accepted=bns,
        n_runs=len(rs),
        n_accepted=len(acc),
    )
    print(
        f"| {arm} | {len(rs)} | {len(acc)} | {bns[0]:.3e} | {out[arm]['bn_max']:.3e} | "
        f"{bns[0]:.3e} .. {bns[-1]:.3e} | {best} |"
    )
if all(a in out for a in ("planar", "hinged", "free")):
    p, h, f = (out[a]["bn"] for a in ("planar", "hinged", "free"))
    out["R"], out["planar_over_hinged"], out["hinged_over_free"] = (
        math.log(p / h) / math.log(p / f),
        p / h,
        h / f,
    )
    print(f"\nR = {out['R']:.3f}; planar/hinged {p / h:.1f}x; hinged/free {h / f:.2f}x")
json.dump(out, open(out_f, "w"), indent=1)
