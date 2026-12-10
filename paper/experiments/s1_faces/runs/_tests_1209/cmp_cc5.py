import sys, os
E = "/home/singh/Documents/DESC2-paper/paper/experiments"
sys.path.insert(0, E + "/tools/lib"); sys.path.insert(0, "/home/singh/Documents/DESC2-paper")
from desc import set_device; set_device("cpu")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import dense_check as D
from desc.io import load
from desc.grid import LinearGrid
from desc.coils import coil_source_grid
eq = D.load_equilibrium(E + "/inputs/equilibria/jorge_vac.h5")
runs = {"old (Modal, eval 25x25, all nbrs)": E + "/s1_faces/runs/JORGE/arc4/nocap/s0/result.h5",
        "new (eval 25x100, 5 nbrs, cc-k 30k)": E + "/s1_faces/runs/_tests_1209/arc4_s0_cc5_e100/result.h5"}
def bn(cs, M, N, sym=True):
    g = LinearGrid(rho=1.0, M=M, N=N, NFP=eq.NFP, sym=sym)
    d = eq.compute(["x", "n_rho", "|e_theta x e_zeta|"], grid=g, basis="rpz")
    B = np.asarray(cs.compute_magnetic_field(d["x"], basis="rpz", source_grid=coil_source_grid(cs)))
    Bn = np.abs(np.sum(B * d["n_rho"], 1)); w = d["|e_theta x e_zeta|"] * g.weights
    return np.sum(Bn * w) / np.sum(np.linalg.norm(B, axis=1) * w), g, Bn / np.linalg.norm(B, axis=1).mean()
fig = plt.figure(figsize=(14, 9))
for i, (lab, p) in enumerate(runs.items()):
    cs = load(p)
    o25 = bn(cs, 25, 25)[0]; o100 = bn(cs, 25, 100)[0]; f, g, m = bn(cs, 128, 256, sym=False)
    print(f"{lab}: aw-bn grid25x25 {o25:.3e}  grid25x100 {o100:.3e}  fine128x256 {f:.3e}  ratio fine/25x25 {f/o25:.2f} fine/25x100 {f/o100:.2f}")
    ax = fig.add_subplot(2, 2, 2 * i + 1)
    t = g.nodes[:, 1].reshape(g.num_zeta, g.num_theta) if False else None
    th = g.nodes[:, 1]; ze = g.nodes[:, 2]
    sc = ax.tricontourf(ze, th, m, levels=40, vmax=0.06, cmap="magma"); plt.colorbar(sc, ax=ax)
    ax.set_title(f"{lab}\n|B.n|/<|B|> fine grid, mean {f:.2e}"); ax.set_xlabel("zeta"); ax.set_ylabel("theta")
    ax3 = fig.add_subplot(2, 2, 2 * i + 2, projection="3d")
    s = eq.compute(["X", "Y", "Z"], grid=LinearGrid(rho=1.0, M=30, N=60, NFP=1, endpoint=True))
    X, Y, Z = (s[k].reshape(61 + 60, -1) if False else s[k] for k in "XYZ")
    ax3.plot_trisurf(X, Y, Z, color="lightblue", alpha=0.25, linewidth=0)
    for c in D.leaf_coils(cs) if False else cs:
        for cc in (c if hasattr(c, "__len__") else [c]):
            P = np.asarray(cc.compute("x", grid=LinearGrid(N=400), basis="xyz")["x"])
            ax3.plot(P[:, 0], P[:, 1], P[:, 2], "k", lw=1)
    ax3.set_box_aspect((1, 1, 0.4)); ax3.set_axis_off(); ax3.view_init(55, -60); ax3.set_title(lab)
plt.tight_layout(); plt.savefig(os.path.dirname(__file__) + "/jorge_cc5_vs_old.png", dpi=110)
