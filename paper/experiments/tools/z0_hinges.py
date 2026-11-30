"""Hinge parameters for two-face arcs with both hinges on z = 0 (z = 0 crossings).

    python paper/experiments/tools/z0_hinges.py COILS.h5        prints  s0,s1;s0,s1;...

For every unique coil of COILS.h5 (in leaf order, as the poster's make_start.py iterates
them), the curve parameters s in [0, 2 pi) where z(s) = 0: z on 20000 uniform nodes,
sign changes located by linear interpolation (a parameter error ~3e-4 rad, sub-mm on
these coils). With more than two crossings the innermost and outermost (smallest and
largest R) are kept, so the chord runs inboard-outboard. The output is the --hinge-s
argument of make_start.py --rep arc --B 2: arcs fitted with their hinges ON the joint
plane, so stage2.py --fix-hinge-z 0 moves them by ~0 instead of snapping them (fitted at
the inboard/outboard extremes, the hinges of tilted coils sit up to ~1 a off z = 0, and
the snap broke d_pc by up to 32% on design F: s3_compare_F/LOG.md). Prints the largest
|z| at the chosen parameters to stderr.
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "lib")
)
import device  # noqa: E402

device.setup(default="cpu")

import numpy as np  # noqa: E402
from dense_check import leaf_coils  # noqa: E402

from desc.grid import LinearGrid  # noqa: E402
from desc.io import load  # noqa: E402

NS = 20000
s = np.linspace(0, 2 * np.pi, NS, endpoint=False)
grid = LinearGrid(zeta=s)
groups, zmax = [], 0.0
for c in leaf_coils(load(sys.argv[1])):
    x = np.asarray(c.compute("x", grid=grid, basis="xyz")["x"])
    z, R = x[:, 2], np.hypot(x[:, 0], x[:, 1])
    j = np.where(np.sign(z) != np.sign(np.roll(z, -1)))[0]
    if j.size < 2:
        raise SystemExit(f"a coil crosses z = 0 {j.size} times; needs 2")
    k = (j + 1) % NS
    w = z[j] / (z[j] - z[k])  # linear interpolation between nodes j and j + 1
    sc = s[j] + w * (2 * np.pi / NS)
    Rc = R[j] + w * (R[k] - R[j])
    pick = [int(np.argmin(Rc)), int(np.argmax(Rc))]
    hs = np.sort(np.mod(sc[pick], 2 * np.pi))
    xh = np.asarray(c.compute("x", grid=LinearGrid(zeta=hs), basis="xyz")["x"])
    zmax = max(zmax, float(np.abs(xh[:, 2]).max()))
    groups.append(",".join(f"{v:.10f}" for v in hs))
print(f"z0_hinges: largest |z| at the hinges {zmax:.2e} m", file=sys.stderr)
print(";".join(groups))
