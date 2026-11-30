"""Near-axis stage: a quasisymmetric near-axis field and two-face coils that reproduce it, optimized together.

    python run_na2.py --nfp 2 --nc 5 --iota 0.42 --a 0.12 --dpc ... --dcc ... --Lmax ... --kmax ... --out runs/NAME
    (run from anywhere; CPU; writes NAME.npz (the state) and NAME.json (arguments, start and final report))

After Giuliani et al., JCP 2022: the coils are fitted to the near-axis field and its gradient ON THE AXIS, not to
B.n on a surface. Units: lengths in m with the axis length fixed to 2 pi (major radius ~ 1 m), B0 = 1 T, currents in
units of mu0 / (4 pi) (so B = sum_i I_i oint dl x r / |r|^3).

UNKNOWNS p (layout in folded.Layout)
  axis     R(phi) = sum_{k=0..Kax} rc_k cos(k nfp phi),  Z(phi) = sum_{k=1..Kax} zs_k sin(k nfp phi)
  eta_bar  first-order near-axis parameter (B = B0 (1 + r eta_bar cos theta) to first order)
  coils    nc unique coils per half period, each (folded.coil_arcs): two hinges Ha, Hb ((R, phi) at z = 0 for
           --mode z0, so z = 0 holds by construction; (R, phi, z) for --mode free), the tilts alpha_u, alpha_l of
           the two arc planes about the chord, the sine coefficients a_u[1..K], a_l[1..K] of each arc
           (w(t) = |c| sum_k a_k sin(k pi t)), and the current I. The full set is these coils, their stellarator
           images and the nfp rotations.
  B2c      (--order 2 only) the second-order near-axis parameter
  iota is not an unknown: it follows from the sigma equation (nae.NearAxis.solve) at each evaluation.

OBJECTIVE  min 1/2 sum r^2. Axis quantities are sampled at nphi points phi_j on one field period, with
dl_j = |dx/dphi| and dphi = 2 pi / (nfp nphi), so sum_j f_j^2 dl_j dphi ~ int f^2 dl over one period.
Target rows (r = the expression below; nothing is normalized unless written):
  B        sqrt(w1) (B_coils(x_j) - B0 t_j) sqrt(dl_j dphi)                3 nphi rows   (T)
  G        sqrt(w1) (gradB_coils(x_j) - gradB_QS(x_j)) sqrt(dl_j dphi)     9 nphi rows   (T/m), gradB_QS from
           Giuliani eq. (3) (nae.py)
  iota     (iota - iota0) / iota0                                         1 row (weight 1; iota0 = --iota)
  Lax      (axis length - 2 pi) / (2 pi)                                  1 row (weight 1): fixes the size
  B20      (--order 2) sqrt(w2) (B20_j - <B20>) sqrt(dl_j / sum dl) / B0   nphi rows: second-order QS breaking
  GG       (--order 2) sqrt(wgg) (a / 2) (gradgradB_coils - gradgradB_QS) sqrt(dl_j dphi)   27 nphi rows; the a/2
           factor makes it the field error at r = a
  hlevel   (--mode free, --wlevel > 0) sqrt(wlevel) (z_a - z_b) / a       nc rows: each coil's hinges level
  planar   (--wplanar > 0) sqrt(wplanar) (alpha_u + alpha_l)              nc rows: no fold
  reg_len  (--wlen > 0) sqrt(wlen) L_i / L_max                            nc rows: length regularizer
  reg_bend (--wbend > 0) sqrt(wbend) (kappa / kappa_max) sqrt(ds / L_i)   per arc node: squares sum to
           wbend int (kappa / kappa_max)^2 ds / L_i
Bound rows: PENALTIES, not hard constraints. Each value s with bounds [lo, hi] gives the row
  r = (sqrt(wpen) / scale) (max(0, s - hi) - max(0, lo - s)),
so a violation by a fraction f of the bound costs wpen f^2 / 2 (scale = the bound itself unless noted).
  dpc      every coil node (both arcs, 2 NPT per coil) to the first-order near-axis surface at r = a
           (x + a (X1c cos th n + (Y1s sin th + Y1c cos th) b), ntheta x nphi points on periods -1, 0, 1)  >= dpc
  dcc      every coil node to every node of every other coil of the full set (its own stellarator image
           included)                                                                                       >= dcc
  kappa    curvature at every arc node, 2 (NPT + 1) per coil (hinge corners not counted)                   <= kmax
  Lcoil    polyline length of each coil                                                                     <= Lmax
  I        each current, in [0, imax Iref] with Iref = 0.5 / (2 nfp nc) the uniform current giving B ~ 1
           at R ~ 1 (scale Iref; --imax <= 0: no upper bound)
  elong    (--emax > 0) first-order elongation of the near-axis cross-section, per axis node              <= emax
  zaxis    (--zmax > 0) |Z(phi_j)| of the axis                                                            <= zmax
  hz       (--mode free, --hzmax > 0) |z| of every hinge                                                  <= hzmax
  htilt    (--mode free, --tiltmax > 0) |tan(tilt)| of each coil's hinge line from horizontal      <= tan(tiltmax)
  Distances are smooth: soft-min over the 8 nearest nodes (picked without derivatives) with tau = 2 mm, which
  under-reads a distance by at most tau log 8 = 4.2 mm (`nearest`).

SOLVER  lsq_composite (desc/optimize/least_squares_composite.py): trust-region least squares whose model keeps the
bound rows' max(0, .) kinks exact; x_scale "jac", ftol 1e-10, xtol 1e-12, gtol 1e-8, --maxiter, --hessian
(secant: quasi-Newton second-order term; gn: Gauss-Newton).

START  --init NAME continues a saved state (any argument may change: that is how cont.py continues a run under new
bounds or weights). Otherwise: axis from --axis0, eta_bar from --eta0, helicity counted from the start axis
(fixed afterwards), coils sized to clear the r = a surface by 1.6 dpc, currents uniform, oriented so B is along
+phi; --seed >= 0 randomizes the axis, eta_bar and coils.
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import device; device.setup(default="cpu")
sys.path.insert(0, os.path.join(HERE, "lib", "near_axis"))  # folded, nae, nae2 (+ pylib)
import numpy as np
import jax
import jax.numpy as jnp
from desc.optimize.least_squares_composite import lsq_composite

from nae import NearAxis, helicity, elongation
from nae2 import second_order
from folded import Layout, coil_arcs, full_coilset, B_and_gradB, arc_curvature, coil_length, NPT, biot_savart

ap = argparse.ArgumentParser()
ap.add_argument("--nfp", type=int, default=4)
ap.add_argument("--nc", type=int, default=4)
ap.add_argument("--K", type=int, default=5)
ap.add_argument("--Kax", type=int, default=5)
ap.add_argument("--mode", default="z0", choices=["z0", "free"])
ap.add_argument("--iota", type=float, default=1.25)
ap.add_argument("--axis0", default="1,0.17;0,-0.13")
ap.add_argument("--eta0", type=float, default=1.6)
ap.add_argument("--rcoil", type=float, default=0.42, help="initial coil half-chord")
ap.add_argument("--a", type=float, default=0.124, help="minor radius of the NAE surface used for clearance")
ap.add_argument("--dpc", type=float, default=0.11, help="min coil - NAE surface (r = a) distance")
ap.add_argument("--dcc", type=float, default=0.0585)
ap.add_argument("--Lmax", type=float, default=2.93)
ap.add_argument("--kmax", type=float, default=13.7)
ap.add_argument("--imax", type=float, default=2.0, help="each current in [0, imax x uniform]; <= 0 disables")
ap.add_argument("--emax", type=float, default=0.0, help="max NAE elongation; <= 0 disables")
ap.add_argument("--hzmax", type=float, default=0.0,
                help="--mode free: bound rows |z| <= hzmax on every hinge (<= 0: no bound)")
ap.add_argument("--wlevel", type=float, default=0.0,
                help="--mode free: weight of the per-coil LEVEL rows (z_a - z_b) / a, target 0: each coil's two hinges "
                     "at one height (a horizontal joint per coil); 1e4 holds them level to ~1e-5 m")
ap.add_argument("--tiltmax", type=float, default=0.0,
                help="--mode free: bound rows |hinge line tilt from horizontal| <= tiltmax degrees per coil "
                     "(dz / horizontal distance between the coil's two hinges); <= 0: no bound. For exactly level use --wlevel")
ap.add_argument("--wplanar", type=float, default=0.0,
                help="weight of the per-coil PLANAR rows (alpha_u + alpha_l), target 0: both arcs in one plane (no "
                     "fold; the coil is a planar curve, still two sine-series arcs meeting at the hinges)")
ap.add_argument("--zmax", type=float, default=0.0, help="max |Z| of the expansion axis (bound rows); <= 0 disables")
ap.add_argument("--wlen", type=float, default=0.0, help="regularizer: weight of sum_i (L_i / L_max)^2 (target 0)")
ap.add_argument("--wbend", type=float, default=0.0, help="regularizer: weight of sum_i int (kappa / kappa_max)^2 ds / L_i")
ap.add_argument("--order", type=int, default=1, choices=[1, 2], help="2: add second-order QS (B20 rows, free B2c) and coil grad grad B matching")
ap.add_argument("--w1", type=float, default=1.0, help="weight of the first-order B and gradB rows (keep first order stiff at second order)")
ap.add_argument("--w2", type=float, default=1e-3, help="order 2: weight of the B20 - <B20> rows (second-order QS breaking)")
ap.add_argument("--wgg", type=float, default=1.0, help="order 2: weight of the grad grad B rows (times a/2, so they measure field error at r = a)")
ap.add_argument("--B2c0", type=float, default=0.0, help="order 2: initial B2c when starting from a first-order run")
ap.add_argument("--wpen", type=float, default=100.0, help="weight^2 of the (normalized) bound rows")
ap.add_argument("--nphi", type=int, default=41)
ap.add_argument("--ntheta", type=int, default=48)
ap.add_argument("--maxiter", type=int, default=600)
ap.add_argument("--hessian", default="secant", choices=["gn", "secant"])
ap.add_argument("--seed", type=int, default=-1, help="-1: no randomization")
ap.add_argument("--init", default=None, help="start from a saved npz (same layout)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

L = Layout(a.nfp, a.nc, a.K, a.Kax, a.mode)
na = NearAxis(a.nfp, a.nphi)
Iref = 0.5 / (2 * a.nfp * a.nc)  # uniform current giving B0 ~ 1 at R ~ 1 (mu0/4pi units)
rng = np.random.default_rng(a.seed if a.seed >= 0 else 0)
rand = a.seed >= 0

# ---------------- initial guess ----------------
if a.init:
    d = np.load(a.init + ".npz")
    p0 = jnp.asarray(d["p"])
    hel = float(d["hel"])
    if str(d["mode"]) == "z0" and a.mode == "free":  # z = 0 hinges -> free hinges starting at z = 0
        L0 = Layout(a.nfp, a.nc, a.K, a.Kax, "z0")
        C0 = np.asarray(p0[L0.n_axis:L0.n]).reshape(a.nc, L0.per)
        zc = np.zeros((a.nc, 1))
        Cf = np.concatenate([C0[:, :2], zc, C0[:, 2:4], zc, C0[:, 4:]], axis=1)
        p0 = jnp.concatenate([p0[:L0.n_axis], jnp.asarray(Cf.ravel()), p0[L0.n:]])
    if a.order == 2 and p0.shape[0] == L.n:  # first-order run -> append B2c
        p0 = jnp.concatenate([p0, jnp.array([a.B2c0])])
    if a.order == 1 and p0.shape[0] == L.n + 1:
        raise SystemExit("--order 1 cannot continue a second-order run")
else:
    rcl, zsl = [np.array([float(v) for v in s.split(",")]) for s in a.axis0.split(";")]
    rc = np.zeros(a.Kax + 1); rc[: len(rcl)] = rcl
    zs = np.zeros(a.Kax + 1); zs[: len(zsl)] = zsl
    rc_base, zs_base, eta0 = rc.copy(), zs.copy(), a.eta0
    for attempt in range(200):  # randomized starts: redraw until the NAE elongation is within the cap
        rc, zs, eta0 = rc_base.copy(), zs_base.copy(), a.eta0
        if rand:
            rc[1:] *= rng.uniform(0.5, 1.3)
            zs[1:] *= rng.uniform(0.5, 1.3)
            eta0 *= rng.uniform(0.7, 1.3)
        g = na.geometry(jnp.asarray(rc), jnp.asarray(zs))
        hel = helicity(g["n"], na.phi, a.nfp)
        q0 = na.solve(jnp.asarray(rc), jnp.asarray(zs), eta0, hel, iota0=a.iota)
        e0 = float(elongation(q0["X1c"], q0["Y1s"], q0["Y1c"]).max())
        if not rand or a.emax <= 0 or e0 <= a.emax:
            break
    else:
        raise SystemExit(f"no randomized start within elongation {a.emax}")
    # coil sizing from the NAE surface at r = a (one period, fine theta)
    th = np.linspace(0, 2 * np.pi, 181, endpoint=False)
    X1 = np.asarray(q0["X1c"])[:, None] * np.cos(th)
    Y1 = np.asarray(q0["Y1s"])[:, None] * np.sin(th) + np.asarray(q0["Y1c"])[:, None] * np.cos(th)
    P = (np.asarray(q0["x"])[:, None] + a.a * (X1[..., None] * np.asarray(q0["n"])[:, None]
                                               + Y1[..., None] * np.asarray(q0["b"])[:, None])).reshape(-1, 3)
    Pr, Pp, Pz = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0]), P[:, 2]
    dph = 2 * np.pi / a.nfp / a.nphi
    m = 1.6 * a.dpc
    rows = []
    for i in range(a.nc):
        ph = np.pi / a.nfp * (i + 0.5) / a.nc
        sel = np.abs(np.angle(np.exp(1j * (Pp - ph)))) < 2.5 * dph
        R_, Z_ = Pr[sel], Pz[sel]
        Ra, Rb = R_.min() - 1.5 * m, R_.max() + 1.5 * m
        if rand:
            Ra -= rng.uniform(0, 0.3) * m; Rb += rng.uniform(0, 0.3) * m
        t_ = (R_ - Ra) / (Rb - Ra)
        sn = np.sin(np.pi * t_)
        hu = max(0.05, np.max((Z_ + m) / sn))      # upper sine arch clearing every point by m
        hl = max(0.05, np.max((-Z_ + m) / sn))     # lower
        au = np.zeros(a.K); al = np.zeros(a.K)
        au[0], al[0] = hu / (Rb - Ra), hl / (Rb - Ra)
        tu = tl = 0.0
        if rand:
            au[1:] = rng.normal(0, 0.02, a.K - 1); al[1:] = rng.normal(0, 0.02, a.K - 1)
            tu, tl = rng.normal(0, 0.15, 2)
        if a.mode == "z0":
            hinge = [Ra, ph, Rb, ph]
        else:
            hinge = [Ra, ph, 0.0, Rb, ph, 0.0]
        rows.append(hinge + [tu, tl] + list(au) + list(al) + [Iref])
    C = np.array(rows)
    p0 = L.join(jnp.asarray(rc), jnp.asarray(zs), eta0, jnp.asarray(C))
    X, I = full_coilset(L.split(p0)[3], L)
    B, _ = B_and_gradB(g["x"][0], X, I)
    if float(jnp.dot(B, g["t"][0])) < 0:  # orientation: currents positive with B along +phi
        # reverse each coil: swap the hinges; each arc keeps its side, so its tilt flips sign (the chord
        # reversed) and w(t) -> w(1 - t), i.e. a_k -> (-1)^(k+1) a_k
        nh, K = L.nh, a.K
        Hs = C[:, :nh].copy()
        C[:, : nh // 2], C[:, nh // 2: nh] = Hs[:, nh // 2:], Hs[:, : nh // 2]
        C[:, nh: nh + 2] *= -1
        sgn = (-1.0) ** (np.arange(1, K + 1) + 1)
        C[:, nh + 2: nh + 2 + K] *= sgn
        C[:, nh + 2 + K: nh + 2 + 2 * K] *= sgn
        p0 = L.join(jnp.asarray(rc), jnp.asarray(zs), eta0, jnp.asarray(C))
        X, I = full_coilset(L.split(p0)[3], L)
        B, _ = B_and_gradB(g["x"][0], X, I)
    assert float(jnp.dot(B, g["t"][0])) > 0, "could not orient the coils"

if a.order == 2 and p0.shape[0] == L.n:
    p0 = jnp.concatenate([p0, jnp.array([a.B2c0])])
NP = L.n + (1 if a.order == 2 else 0)
print(f"nfp {a.nfp} nc {a.nc} mode {a.mode} helicity {hel} nparams {NP} order {a.order} seed {a.seed}", flush=True)

theta = jnp.asarray(np.linspace(0, 2 * np.pi, a.ntheta, endpoint=False))
rot = [jnp.asarray(np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]]))
       for t in (-2 * np.pi / a.nfp, 0.0, 2 * np.pi / a.nfp)]


def nae_surface(q):
    """Points of the first-order NAE surface at r = a, periods -1, 0, 1 (covers every independent coil)."""
    X1 = q["X1c"][:, None] * jnp.cos(theta)[None]
    Y1 = q["Y1s"][:, None] * jnp.sin(theta)[None] + q["Y1c"][:, None] * jnp.cos(theta)[None]
    P = q["x"][:, None] + a.a * (X1[..., None] * q["n"][:, None] + Y1[..., None] * q["b"][:, None])
    P = P.reshape(-1, 3)
    return jnp.concatenate([P @ R.T for R in rot])


def nearest(p, S, k=8, tau=0.002):
    """Smooth distance from each p to the point set S: soft-min over its k nearest nodes (chosen without
    derivatives), -tau log sum exp(-d / tau). A plain argmin is kinked wherever the nearest node changes, which
    stalls the trust region on active clearance bounds. Underestimates the distance by at most tau log k (safe)."""
    sp, sS = jax.lax.stop_gradient(p), jax.lax.stop_gradient(S)
    idx = jnp.argsort(jnp.sum((sp[:, None] - sS[None]) ** 2, -1), 1)[:, :k]
    d = jnp.linalg.norm(p[:, None] - S[idx], axis=-1)
    return -tau * jax.scipy.special.logsumexp(-d / tau, axis=1)


def coil_GG(r, X, I):
    """Coils' grad grad B at r, GG[i, j, k] = d_i d_j B_k."""
    H = jax.jacfwd(jax.jacfwd(biot_savart))(r, X, I)  # H[k, i, j] = d^2 B_k / dr_i dr_j
    return jnp.transpose(H, (1, 2, 0))


def pieces(p):
    rc, zs, eta, C = L.split(p[:L.n])
    q = na.solve(rc, zs, eta, hel, iota0=a.iota)
    X, I = full_coilset(C, L)
    BG = jax.lax.map(lambda r: B_and_gradB(r, X, I), q["x"])  # sequential: vmap made the Jacobian 5 GB at 32 coils
    if a.order == 2:
        q["r2"] = second_order(q, p[L.n])
        q["GGc"] = jax.lax.map(lambda r: coil_GG(r, X, I), q["x"])
    return rc, zs, eta, C, q, X, I, BG


# Row layout: (name, number of rows, kind) with kind "t" = target row (residual = the value, already weighted
# in fun_raw) or "b" = bound row (penalty; bounds and scale in BOUNDS). Order = the order fun_raw emits them.
def rows_spec():
    nn = 2 * NPT  # nodes per coil (both arcs, hinges once)
    spec = [("B", a.nphi * 3, "t"), ("G", a.nphi * 9, "t"), ("iota", 1, "t"), ("Lax", 1, "t"),
            ("dpc", a.nc * nn, "b"), ("dcc", a.nc * nn, "b"), ("kappa", a.nc * 2 * (NPT + 1), "b"),
            ("Lcoil", a.nc, "b"), ("I", a.nc, "b")]
    if a.emax > 0:
        spec.append(("elong", a.nphi, "b"))
    if a.zmax > 0:
        spec.append(("zaxis", a.nphi, "b"))
    if a.order == 2:
        spec += [("B20", a.nphi, "t"), ("GG", a.nphi * 27, "t")]
    if a.mode == "free" and a.hzmax > 0:
        spec.append(("hz", 2 * a.nc, "b"))
    if a.mode == "free" and a.wlevel > 0:
        spec.append(("hlevel", a.nc, "t"))
    if a.mode == "free" and a.tiltmax > 0:
        spec.append(("htilt", a.nc, "b"))
    if a.wplanar > 0:
        spec.append(("planar", a.nc, "t"))
    if a.wlen > 0:
        spec.append(("reg_len", a.nc, "t"))
    if a.wbend > 0:
        spec.append(("reg_bend", a.nc * 2 * (NPT + 1), "t"))
    return spec


SPEC = rows_spec()
TILT = float(np.tan(np.radians(max(a.tiltmax, 0.0))))
wb = np.sqrt(a.wpen)
# name: (lo, hi, row weight sqrt(wpen) / scale); see the module docstring
BOUNDS = dict(dpc=(a.dpc, np.inf, wb / a.dpc), dcc=(a.dcc, np.inf, wb / a.dcc), kappa=(-np.inf, a.kmax, wb / a.kmax),
              Lcoil=(-np.inf, a.Lmax, wb / a.Lmax), I=(0.0, a.imax * Iref if a.imax > 0 else np.inf, wb / Iref),
              elong=(-np.inf, a.emax, wb / max(a.emax, 1)),
              zaxis=(-a.zmax, a.zmax, wb / max(a.zmax, 1e-3)),
              hz=(-a.hzmax, a.hzmax, wb / max(a.hzmax, 1e-3)),
              htilt=(-TILT, TILT, wb / max(TILT, 1e-3)))
# Every row is multiplied by wrow (1 for targets); bounds are passed to the solver pre-multiplied (lo_s, hi_s)
lo, hi, tgt, isb, wrow = [], [], [], [], []
for name, n, kind in SPEC:
    if kind == "t":
        lo += [-np.inf] * n; hi += [np.inf] * n; tgt += [0.0] * n; isb += [False] * n; wrow += [1.0] * n
    else:
        l_, h_, w_ = BOUNDS[name]
        lo += [l_] * n; hi += [h_] * n; tgt += [0.0] * n; isb += [True] * n; wrow += [w_] * n
wrow = np.array(wrow)
lo_s, hi_s, tgt_s = np.array(lo) * wrow, np.array(hi) * wrow, np.array(tgt)
isb = np.array(isb)


def hinge_tilt(C):
    """tan of each coil's hinge-line tilt from horizontal; hinges are (R, phi, z) at C[:, 0:3] and C[:, 3:6]"""
    dx = C[:, 0] * jnp.cos(C[:, 1]) - C[:, 3] * jnp.cos(C[:, 4])
    dy = C[:, 0] * jnp.sin(C[:, 1]) - C[:, 3] * jnp.sin(C[:, 4])
    return (C[:, 2] - C[:, 5]) / jnp.sqrt(dx**2 + dy**2)


def fun_raw(p):
    """Unweighted bound values and weighted target rows, in rows_spec order (module docstring)."""
    rc, zs, eta, C, q, X, I, (Bc, Gc) = pieces(p)
    w = jnp.sqrt(q["dl"] * 2 * jnp.pi / a.nfp / a.nphi)  # sqrt(dl_j dphi): arclength quadrature on one period
    out = [jnp.sqrt(a.w1) * ((Bc - q["B"]) * w[:, None]).ravel(), jnp.sqrt(a.w1) * ((Gc - q["G"]) * w[:, None, None]).ravel(),
           jnp.atleast_1d((q["iota"] - a.iota) / a.iota),
           # full axis length = nfp x one period = sum dl_j (2 pi / nphi)
           jnp.atleast_1d((jnp.sum(q["dl"]) * 2 * jnp.pi / a.nphi - 2 * jnp.pi) / (2 * jnp.pi))]
    S = nae_surface(q)
    dpc, dcc, kap, Ls, bend = [], [], [], [], []
    for i in range(a.nc):
        (xu, x1u, x2u), (xl, x1l, x2l), _ = coil_arcs(C[i], L)
        pts = jnp.concatenate([xu, xl[1:-1]])  # coil i's nodes, each hinge once (2 NPT points)
        dpc.append(nearest(pts, S))
        # every node of every other coil of the full set (X[i] is coil i itself; its image is X[nc + i])
        others = jnp.concatenate([X[:i], X[i + 1:]])[:, :-1].reshape(-1, 3)
        dcc.append(nearest(pts, others))
        kap.append(jnp.concatenate([arc_curvature(x1u, x2u), arc_curvature(x1l, x2l)]))
        Ls.append(coil_length(C[i], L))
        if a.wbend > 0:  # (kappa / kappa_max) sqrt(ds / L): squares sum to int (kappa/kappa_max)^2 ds / L
            ds = jnp.concatenate([jnp.linalg.norm(x1u, axis=-1), jnp.linalg.norm(x1l, axis=-1)]) / NPT
            bend.append(kap[-1] / a.kmax * jnp.sqrt(ds / Ls[-1]))
    # bound values (penalized against BOUNDS after the wrow scaling); C[:, -1] = the currents
    out += [jnp.concatenate(dpc), jnp.concatenate(dcc), jnp.concatenate(kap), jnp.stack(Ls), C[:, -1]]
    if a.emax > 0:
        out.append(elongation(q["X1c"], q["Y1s"], q["Y1c"]))
    if a.zmax > 0:
        out.append(q["Z"])
    if a.order == 2:
        wq = jnp.sqrt(q["dl"] / jnp.sum(q["dl"]))
        out.append(jnp.sqrt(a.w2) * q["r2"]["B20_anomaly"] * wq / q["B0"])
        out.append(jnp.sqrt(a.wgg) * (a.a / 2) * ((q["GGc"] - q["r2"]["GG"]) * w[:, None, None, None]).ravel())
    if a.mode == "free" and a.hzmax > 0:
        out.append(jnp.concatenate([C[:, 2], C[:, 5]]))
    if a.mode == "free" and a.wlevel > 0:
        out.append(jnp.sqrt(a.wlevel) * (C[:, 2] - C[:, 5]) / a.a)
    if a.mode == "free" and a.tiltmax > 0:
        out.append(hinge_tilt(C))
    if a.wplanar > 0:
        out.append(jnp.sqrt(a.wplanar) * (C[:, L.nh] + C[:, L.nh + 1]))
    if a.wlen > 0:
        out.append(jnp.sqrt(a.wlen) * jnp.stack(Ls) / a.Lmax)
    if a.wbend > 0:
        out.append(jnp.sqrt(a.wbend) * jnp.concatenate(bend))
    return jnp.concatenate(out)


fun = jax.jit(lambda p: fun_raw(p) * wrow)  # the rows the solver sees (bound rows still before max(0, .))
jac = jax.jit(jax.jacfwd(lambda p: fun_raw(p) * wrow))


def reg_slices():
    """Row slices of the regularizers, to separate them from the field cost in the report."""
    out, k = [], 0
    for name, n, kind in SPEC:
        if name.startswith("reg_"):
            out.append(slice(k, k + n))
        k += n
    return out


def blocks(s):
    """Split a row vector into its rows_spec blocks."""
    out, k = {}, 0
    for name, n, kind in SPEC:
        out[name] = np.asarray(s[k:k + n]); k += n
    return out


def report(p, tag, extra=None):
    """Print and return the cost split (field / bounds / regularizers) and the coil and axis diagnostics."""
    rc, zs, eta, C, q, X, I, (Bc, Gc) = pieces(p)
    sraw = blocks(np.asarray(fun_raw(p)))
    r = np.where(isb, np.maximum(0, np.asarray(fun(p)) - hi_s) - np.maximum(0, lo_s - np.asarray(fun(p))),
                 np.asarray(fun(p)) - tgt_s)
    gq = na.geometry(rc, zs)
    e = np.asarray(elongation(q["X1c"], q["Y1s"], q["Y1c"]))
    info = dict(tag=tag, cost=float(0.5 * r @ r), cost_targets=float(0.5 * np.sum(r[~isb] ** 2)),
                cost_bounds=float(0.5 * np.sum(r[isb] ** 2)),
                max_dB=float(jnp.max(jnp.linalg.norm(Bc - q["B"], axis=1))),
                max_dG_rel=float(jnp.max(jnp.linalg.norm(Gc - q["G"], axis=(1, 2)))
                                 / jnp.max(jnp.linalg.norm(q["G"], axis=(1, 2)))),
                iota=float(q["iota"]), eta=float(eta), hel=helicity(gq["n"], na.phi, a.nfp),
                max_elong=float(e.max()), axis_rc=np.asarray(rc).round(5).tolist(),
                axis_zs=np.asarray(zs).round(5).tolist(),
                max_abs_Zaxis=float(np.abs(np.asarray(gq["Z"])).max()),
                min_dpc=float(sraw["dpc"].min()), min_dcc=float(sraw["dcc"].min()),
                max_kappa=float(sraw["kappa"].max()), Lcoil=sraw["Lcoil"].round(3).tolist(),
                I_over_uniform=(sraw["I"] / Iref).round(3).tolist(),
                n_active_bounds=int(np.sum(isb & (r != 0))),
                L_total=float(np.sum(sraw["Lcoil"])),
                coil_R_max=float(np.max(np.hypot(np.asarray(X)[:a.nc, :, 0], np.asarray(X)[:a.nc, :, 1]))),
                coil_absz_max=float(np.max(np.abs(np.asarray(X)[:a.nc, :, 2]))),
                mean_kappa2=float(np.mean((sraw["kappa"] / a.kmax) ** 2)),
                cost_reg=float(0.5 * sum(np.sum(np.asarray(fun(p))[sl] ** 2) for sl in reg_slices())))
    info["cost_field"] = info["cost_targets"] - info["cost_reg"]
    info["fold_deg"] = np.degrees(np.asarray(C[:, L.nh] + C[:, L.nh + 1])).round(2).tolist()
    info["tilt_u_deg"] = np.degrees(np.asarray(C[:, L.nh])).round(1).tolist()
    if a.wplanar > 0:
        info["cost_field"] -= float(0.5 * np.sum(blocks(np.asarray(fun(p)))["planar"] ** 2))
    if a.mode == "free":
        Cn = np.asarray(C)
        info.update(hinge_z=np.stack([Cn[:, 2], Cn[:, 5]], 1).round(5).tolist(),
                    max_abs_hinge_z=float(np.abs(Cn[:, [2, 5]]).max()),
                    max_hinge_dz=float(np.abs(Cn[:, 2] - Cn[:, 5]).max()),
                    hinge_tilt_deg=np.degrees(np.arctan(np.asarray(hinge_tilt(C)))).round(2).tolist())
        if a.wlevel > 0:
            info["cost_field"] -= float(0.5 * np.sum(blocks(np.asarray(fun(p)))["hlevel"] ** 2))
    if a.order == 2:
        r2 = q["r2"]
        gg = np.asarray(q["GGc"] - r2["GG"])
        info.update(B2c=float(p[L.n]), B20_residual=float(r2["B20_residual"]),
                    max_dGG_rel=float(np.max(np.linalg.norm(gg.reshape(gg.shape[0], -1), axis=1))
                                      / np.max(np.linalg.norm(np.asarray(r2["GG"]).reshape(gg.shape[0], -1), axis=1))))
    if extra:
        info.update(extra)
    print(json.dumps(info), flush=True)
    return info


info0 = report(p0, "init")
t0 = time.time()
res = lsq_composite(lambda x: fun(x), jnp.asarray(p0), lambda x: jac(x), lo_s, hi_s, tgt_s, isb,
                    x_scale="jac", ftol=1e-10, xtol=1e-12, gtol=1e-8, verbose=2, maxiter=a.maxiter,
                    options=dict(hessian=a.hessian))
p = jnp.asarray(res.x)
info = report(p, "final", dict(time_s=round(time.time() - t0), status=str(res.message), nit=int(res.nit)
                               if hasattr(res, "nit") else None, optimality=float(res.optimality)
                               if hasattr(res, "optimality") else None))
np.savez(a.out + ".npz", p=np.asarray(p), order=a.order, hel=hel, mode=a.mode, nfp=a.nfp, nc=a.nc, K=a.K, Kax=a.Kax,
         args=json.dumps(vars(a)))
json.dump(dict(init=info0, final=info, args=vars(a)), open(a.out + ".json", "w"), indent=1)
