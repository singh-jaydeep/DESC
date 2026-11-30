"""Flatten a MixedCoilSet into ONE CoilSet(NFP, sym) and check it is the same coils.

    python paper/experiments/tools/flatten_coils.py IN_mixed.h5 OUT.h5 --eq EQ.h5 \
        [--device cpu]

score_fb.py (and the poster's make_start.py) write arc coils as a MixedCoilSet
of one-coil symmetric CoilSets; CoilSetDistanceRows indexes the independent coils of a
flat CoilSet and fails on that container. This is a container change only: the leaf
coils (and their frozen arc_ref / rotmat / shift) are carried over unchanged. Port of
the poster's coil_sandbox/from_axis/rr02/flatten.py (provenance copy:
inputs/starts/faces/flatten.py), with the sandbox imports replaced by tools/lib.

Checks (the output is written only if all pass): every physical coil's positions on
LinearGrid(N=400) match the input to 1e-12 m (matched as a set: the two containers order
the symmetry images differently); the coil field on the plasma boundary
(LinearGrid(M=12, N=12, NFP)) matches to 1e-12 relative, coil source grid
coil_source_grid(coils) (GL 24 per arc); the same number of physical coils.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "lib"))
import device  # noqa: E402

device.setup(default="cpu")

import argparse  # noqa: E402

import numpy as np  # noqa: E402
from dense_check import leaf_coils, load_equilibrium  # noqa: E402

from desc.coils import CoilSet, coil_source_grid  # noqa: E402
from desc.grid import LinearGrid  # noqa: E402
from desc.io import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--eq", required=True)
a = ap.parse_args()

eq = load_equilibrium(a.eq)
mixed = load(a.src)
inner = list(mixed)
nfp = {int(getattr(c, "NFP", 1)) for c in inner}
sym = {bool(getattr(c, "sym", False)) for c in inner}
if len(nfp) != 1 or len(sym) != 1:
    raise SystemExit(f"inner coil sets disagree on NFP/sym: {nfp} {sym}")
leaves = leaf_coils(mixed)
flat = CoilSet(*leaves, NFP=nfp.pop(), sym=sym.pop())

g = LinearGrid(N=400)
p0 = np.asarray(mixed._compute_position(grid=g))  # (physical coils, nodes, 3)
p1 = np.asarray(flat._compute_position(grid=g))
same_n = p0.shape == p1.shape
dx = max(min(float(np.abs(q - p).max()) for q in p0) for p in p1) if same_n else np.inf
xb = np.asarray(eq.compute("x", grid=LinearGrid(M=12, N=12, NFP=eq.NFP))["x"])
src = coil_source_grid(flat)
B0 = np.asarray(mixed.compute_magnetic_field(xb, basis="rpz", source_grid=src))
B1 = np.asarray(flat.compute_magnetic_field(xb, basis="rpz", source_grid=src))
dB = float(np.abs(B0 - B1).max() / np.abs(B0).max())
print(
    f"flatten {a.src} -> {a.out}: {len(leaves)} leaf coils "
    f"({type(leaves[0]).__name__}), NFP {flat.NFP} sym {flat.sym}, "
    f"{p1.shape[0]} physical (input {p0.shape[0]}); "
    f"max |dx| {dx:.2e} m, max |dB|/|B| {dB:.2e}"
)
if not (same_n and dx < 1e-12 and dB < 1e-12):
    raise SystemExit("FLATTEN CHECK FAILED")
flat.save(a.out)
print(f"wrote {a.out}")
