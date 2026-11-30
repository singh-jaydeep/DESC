"""Perturb a coilset's shape by a set maximum displacement (a nearby start).

    python paper/experiments/tools/perturb_coils.py IN.h5 OUT.h5 --amp 1e-3 --seed 1

Every unique coil's optimizable shape parameters (not the current, not the frozen arc
frame rotmat / shift / arc_ref) move along one random direction (normal, seeded), and
the step is scaled so the largest displacement of any coil point, on 840 nodes per coil,
is exactly --amp metres (the displacement is found by evaluating the perturbed coil, so
the scaling is exact for this step, not a linearization). --keep-hinge-z leaves the
hinge heights unchanged (for starts whose hinges sit on z = 0). Used for the third
polish start of s2 (EXPERIMENTS.md 2.2.6, 2.3: starts perturbed by ~1 mm). Prints the
achieved maximum displacement.
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "lib")
)
import device  # noqa: E402

device.setup(default="cpu")

import argparse  # noqa: E402

import numpy as np  # noqa: E402
from dense_check import leaf_coils  # noqa: E402

from desc.grid import LinearGrid  # noqa: E402
from desc.io import load  # noqa: E402

SKIP = ("current", "rotmat", "shift", "arc_ref")

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--amp", type=float, default=1e-3, help="max displacement (m)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--keep-hinge-z", action="store_true", help="do not move hinge heights")
ap.add_argument(
    "--modes",
    type=int,
    default=None,
    help="low-mode perturbation: Fourier coefficient arrays (r_n, X_n, ...) move only "
    "in modes |n| <= this (center, normal and arc parameters move as usual)",
)
ap.add_argument(
    "--params",
    default=None,
    help="comma list: perturb only these parameters (e.g. r_n: a FourierPlanarCoil's "
    "in-plane shape, coils stay in their planes)",
)
a = ap.parse_args()
only = a.params.split(",") if a.params else None

cs = load(a.src)
coils = leaf_coils(cs)
grid = LinearGrid(zeta=np.linspace(0, 2 * np.pi, 840, endpoint=False))
rng = np.random.default_rng(a.seed)


def pos(cc):
    """Positions of every unique coil, (coils, nodes, 3)."""
    return np.stack(
        [np.asarray(c.compute("x", grid=grid, basis="xyz")["x"]) for c in cc]
    )


x0 = pos(coils)
base = [dict(c.params_dict) for c in coils]
dirs = [
    {
        k: rng.standard_normal(np.shape(v))
        for k, v in p.items()
        if k in c.optimizable_params
        and k not in SKIP
        and np.size(v)
        and (only is None or k in only)
    }
    for c, p in zip(coils, base)
]
if a.modes is not None:
    for c, d in zip(coils, dirs):
        for k in d:
            if k.endswith("_n") and hasattr(c, k[:-2] + "_basis"):
                n = np.abs(getattr(c, k[:-2] + "_basis").modes[:, 2])
                d[k] = np.where(n <= a.modes, d[k], 0.0)
if a.keep_hinge_z:
    for d in dirs:
        if "hinges" in d:
            h = d["hinges"].reshape(-1, 3)
            h[:, 2] = 0
            d["hinges"] = h.reshape(np.shape(d["hinges"]))


def apply(t):
    """Set every coil to base + t * direction."""
    for c, p, d in zip(coils, base, dirs):
        c.params_dict = {k: np.asarray(p[k]) + t * d[k] for k in d}


apply(1e-6)  # displacement is linear in t for small t; scale, then check exactly
t = 1e-6 * a.amp / np.abs(pos(coils) - x0).max()
apply(t)
dx = float(np.linalg.norm(pos(coils) - x0, axis=-1).max())
apply(t * a.amp / dx)
dx = float(np.linalg.norm(pos(coils) - x0, axis=-1).max())
cs.save(a.out)
print(
    f"perturbed {a.src} -> {a.out}: seed {a.seed}, max displacement {1e3 * dx:.4f} mm"
)
