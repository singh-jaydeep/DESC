"""Small-multiples figure of coil starts: one panel per (row, column), coils in (R, Z).

    python paper/experiments/tools/plot_starts.py OUT.png --eq EQ \
        --pattern 'paper/experiments/inputs/starts/faces/QA_{row}/{col}.h5' \
        --rows s0,s5,s6,s7 --cols planar1,arc2,arc4,arc8 [--coils 0] [--title T]

For a quick look at how different the seeds are. Each panel draws every unique coil of
the start (one half period) in the (R, Z) plane, R = sqrt(x^2 + y^2), on 840 nodes per
coil (a multiple of every B = 2..8, so arc hinges are nodes), the plasma boundary cross-
section at each coil's mean toroidal angle (grey), and the arc hinges (dots). The panel
title gives the start's dense-check margins (value / bound; d_cc and d_pc need >= 1) and
linked count from the <name>.json next to the start, when it has one (the poster
make_start.py writes it), or from score_<name>.json (score_coils.py). A missing file
leaves its panel empty.
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "lib")
)
import device  # noqa: E402

device.setup(default="cpu")

import argparse  # noqa: E402
import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dense_check import leaf_coils, load_equilibrium  # noqa: E402

from desc.grid import LinearGrid  # noqa: E402
from desc.io import load  # noqa: E402

INK, PLASMA, HINGE = "#2b2b2b", "#b8b8b8", "#c2410c"

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--eq", required=True)
ap.add_argument("--pattern", required=True, help="path with {row} and {col}")
ap.add_argument("--rows", required=True)
ap.add_argument("--cols", required=True)
ap.add_argument("--title", default="")
ap.add_argument(
    "--coils", default=None, help="unique-coil indices to draw (default all)"
)
a = ap.parse_args()
rows, cols = a.rows.split(","), a.cols.split(",")

eq = load_equilibrium(a.eq)
NS = 840
sgrid = LinearGrid(zeta=np.linspace(0, 2 * np.pi, NS, endpoint=False))


def section(phi):
    """Boundary cross-section (R, Z) at toroidal angle phi."""
    g = LinearGrid(rho=1.0, theta=np.linspace(0, 2 * np.pi, 181), zeta=np.array([phi]))
    d = eq.compute(["R", "Z"], grid=g)
    return np.asarray(d["R"]), np.asarray(d["Z"])


def margins(path):
    """Title line from the start's make_start json, if any."""
    j = os.path.splitext(path)[0] + ".json"
    sc = os.path.join(os.path.dirname(path), "score_" + os.path.basename(j))
    if os.path.exists(sc):  # score_coils.py record
        r = json.load(open(sc))
        keys = [("dcc", "d_cc"), ("dpc", "d_pc"), ("L", "L"), ("kappa", "k")]
        txt = "  ".join(f"{lab} {r[k + '_over_bound']:.2f}" for k, lab in keys)
        return f"{txt}  link {r['linked']}"
    if not os.path.exists(j):
        return ""
    r = json.load(open(j))
    m, lk = r.get("margins", {}), r.get("metrics", {}).get("linked", "?")
    keys = [("d_cc", "d_cc"), ("d_pc", "d_pc"), ("L", "L"), ("kappa", "k")]
    txt = "  ".join(f"{lab} {m[k]:.2f}" for k, lab in keys if m.get(k) is not None)
    return f"{txt}  link {lk}"


fig, axes = plt.subplots(
    len(rows),
    len(cols),
    figsize=(2.6 * len(cols), 2.6 * len(rows)),
    squeeze=False,
    sharex=True,
    sharey=True,
)
for i, r in enumerate(rows):
    for j, c in enumerate(cols):
        ax = axes[i, j]
        path = a.pattern.format(row=r, col=c)
        ax.set_title(f"{r} {c}", fontsize=8, color=INK, loc="left")
        if not os.path.exists(path):
            ax.text(
                0.5, 0.5, "missing", ha="center", transform=ax.transAxes, fontsize=8
            )
            continue
        cs = load(path)
        leaves = leaf_coils(cs)
        pick = [int(k) for k in a.coils.split(",")] if a.coils else range(len(leaves))
        for coil in (leaves[k] for k in pick):
            x = np.asarray(coil.compute("x", grid=sgrid, basis="xyz")["x"])
            R, Z = np.hypot(x[:, 0], x[:, 1]), x[:, 2]
            phi = float(np.angle(np.mean(x[:, 0] + 1j * x[:, 1])))
            pR, pZ = section(phi)
            ax.plot(pR, pZ, color=PLASMA, lw=1)
            ax.plot(np.r_[R, R[:1]], np.r_[Z, Z[:1]], color=INK, lw=1)
            if hasattr(coil, "B"):
                h = np.arange(int(coil.B)) * NS // int(coil.B)
                ax.plot(R[h], Z[h], "o", ms=3, color=HINGE, zorder=3)
        ax.text(
            0.02, 0.02, margins(path), transform=ax.transAxes, fontsize=6, color=INK
        )
        ax.set_aspect("equal")
for ax in axes.ravel():
    ax.tick_params(labelsize=6, colors="#666666")
    for s in ax.spines.values():
        s.set_color("#cccccc")
top = 1 - 0.35 / fig.get_figheight() if a.title else 1
if a.title:
    fig.suptitle(a.title, fontsize=10, color=INK, y=0.998)
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(a.out, dpi=90)  # under the 500 kB commit-hook limit
print(f"wrote {a.out}")
