import sys
E = "/home/singh/Documents/DESC2-paper/paper/experiments"
sys.path.insert(0, E + "/tools/lib"); sys.path.insert(0, "/home/singh/Documents/DESC2-paper")
from desc import set_device; set_device("cpu")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import dense_check as D
from desc.io import load
from desc.grid import LinearGrid
eq = D.load_equilibrium(E + "/inputs/equilibria/jorge_vac.h5")
runs = [("old arc4/nocap/s0 (Modal)", E + "/s1_faces/runs/JORGE/arc4/nocap/s0/result.h5"),
        ("new: eval 25x100, 5 nbrs, cc-k 30k", E + "/s1_faces/runs/_tests_1209/arc4_s0_cc5_e100/result.h5")]
s = eq.compute(["X", "Y", "Z"], grid=LinearGrid(rho=1.0, M=24, N=90, NFP=1, endpoint=True))
fig, axs = plt.subplots(2, 2, figsize=(14, 11), subplot_kw=dict(projection="3d"))
for j, (lab, p) in enumerate(runs):
    cs = load(p)
    pos = np.asarray(cs._compute_position(grid=LinearGrid(N=600), basis="xyz"))
    for i, (el, az) in enumerate([(90, -90), (8, -60)]):
        ax = axs[i, j]
        ax.plot_trisurf(s["X"], s["Y"], s["Z"], color="lightsteelblue", alpha=0.35, linewidth=0)
        for P in pos:
            ax.plot(P[:, 0], P[:, 1], P[:, 2], "k", lw=1.2)
        r = np.abs(pos).max(); ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r / 2, r / 2)
        ax.set_box_aspect((1, 1, 0.5)); ax.set_axis_off(); ax.view_init(el, az)
        ax.set_title(f"{lab}  ({len(pos)} coils)")
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=100)
