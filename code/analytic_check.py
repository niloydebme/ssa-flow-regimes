"""
Analytic reference for each of the 11 simulated cases, and the deviation of the simulated record from it.

All references are Laplace-space solutions with wellbore storage and skin, inverted with Stehfest (N = 12):
  reservoir response at the well p_r(s) for unit rate, then  p_w = (s p_r + S) / (s (1 + C_D s (s p_r + S))).
- closed square, fault, channel: the infinite-acting cylindrical solution plus line-source images
  (square: the lattice of images of a well at the centre; fault: one image at 2d; channel: images at m W);
- radial composite: inner and outer zones of equal phi ct, continuity of pressure and flux at r = R;
- vertical fracture of finite conductivity: semi-analytic solution of Cinco-Ley and Samaniego (1981),
  uniform-flux segments in the reservoir coupled to linear flow in the fracture;
- double porosity: Warren and Root, pseudo-steady interporosity flow;
- buildups: superposition of the analytic drawdown, dp(tp) - dp(tp + dt) + dp(dt).
The deviation is max |dp_sim - dp_an| / dp_an over each record. Results: data/analytic_check.json.
"""
import json, time
import numpy as np
from paths import RESULTS
from scipy.special import k0, k1, modstruve
from analytic import stehfest_weights
from base_cases import PHI, CT, MU, B, H, RW, C, Q, T

V = stehfest_weights(12); LN2 = np.log(2.0)


def invert(F, tD):
    """Stehfest inversion of F (vectorised in s) at the times tD."""
    tD = np.atleast_1d(tD).astype(float)
    s = (np.arange(1, 13)[None, :] * LN2 / tD[:, None])
    return LN2 / tD * np.sum(V[None, :] * F(s.ravel()).reshape(s.shape), axis=1)


def with_storage_skin(pr, s, CD, S):
    a = s * pr + S
    return a / (s * (1.0 + CD * s * a))


def scales(k, q=Q, Cw=C, L=RW):
    tD = 0.0002637 * k / (PHI * MU * CT * L ** 2)
    pD = k * H / (141.2 * q * B * MU)
    CD = 0.8936 * Cw / (PHI * CT * H * L ** 2)
    return tD, pD, CD


def images_pr(dists_ft):
    """Cylindrical source plus line-source images at the given distances (ft)."""
    rD = np.sort(np.asarray(dists_ft, float) / RW)
    def pr(s):
        u = np.sqrt(s)
        out = k0(u)
        for n, uv in enumerate(u):                 # only images with u r_D < 45 contribute (K0 < 1e-20)
            m = np.searchsorted(rD, 45.0 / uv)
            if m:
                out[n] += np.sum(k0(uv * rD[:m]))
        return out / (s * u * k1(u))
    return pr


def drawdown(pr, k, S, t, q=Q, Cw=C):
    a, b, CD = scales(k, q, Cw)
    return invert(lambda s: with_storage_skin(pr(s), s, CD, S), a * np.asarray(t)) / b


def square_images(L, rmax):
    m = int(np.ceil(rmax / L)) + 1
    i, j = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))
    d = L * np.hypot(i, j).ravel()
    return d[(d > 0) & (d <= rmax)]


def channel_images(W, rmax):
    m = int(np.ceil(rmax / W))
    return W * np.r_[np.arange(1, m + 1), np.arange(1, m + 1)].astype(float)


def composite_pr(k_in, k_out, R):
    """Radial composite, equal phi ct; Bessel functions scaled so that large arguments do not overflow."""
    from scipy.special import i0e, i1e, k0e, k1e
    RD, M = R / RW, k_in / k_out
    def pr(s):
        out = np.empty_like(s)
        for n, sv in enumerate(s):
            u, v = np.sqrt(sv), np.sqrt(sv * M)
            g = np.exp(u - u * RD)
            # p1 = alpha e^{-u RD} I0(u r) + beta K0(u r), p2 = gamma e^{v RD} K0(v r)
            A = np.array([[-u * i1e(u) * g, u * k1(u), 0.0],
                          [i0e(u * RD), k0e(u * RD) * np.exp(-u * RD), -k0e(v * RD)],
                          [u * i1e(u * RD), -u * k1e(u * RD) * np.exp(-u * RD), v / M * k1e(v * RD)]])
            al, be, _ = np.linalg.solve(A, np.array([1.0 / sv, 0.0, 0.0]))
            out[n] = al * i0e(u) * g + be * k0(u)
        return out
    return pr


def Ki0(x):
    """Integral of K0 from 0 to x."""
    x = np.asarray(x, float); out = np.full(x.shape, np.pi / 2)
    m = x < 40
    xm = x[m]
    out[m] = np.pi * xm / 2 * (k0(xm) * modstruve(-1, xm) + k1(xm) * modstruve(0, xm))
    return out


def fracture_pr(FcD, nseg=40):
    """Cinco-Ley finite-conductivity fracture, dimensionless on x_f, unit total rate."""
    e = 0.5 * (1 - np.cos(np.linspace(0, np.pi, nseg + 1)))         # cosine spacing on [0, 1]
    xm = 0.5 * (e[1:] + e[:-1]); dx = np.diff(e)
    def seg_int(u, x, a, b):
        """int_a^b K0(u |x - x'|) dx' for x outside or inside [a, b]."""
        lo, hi = u * (a - x), u * (b - x)
        f = lambda z: np.sign(z) * Ki0(np.abs(z))
        return (f(hi) - f(lo)) / u
    # matrix of fracture-flow integrals: int_0^{x_i} Q(x') dx', Q(x') = 1/(2s) - int_0^{x'} q
    G = np.zeros((nseg, nseg))                                       # int_0^{x_i} int_0^{x'} q_j
    for i in range(nseg):
        for j in range(nseg):
            a, b = e[j], e[j + 1]
            xi = xm[i]
            if xi <= a:
                continue
            hi = min(xi, b)
            # int_a^hi (x' - a) dx' + (xi - b) * (b - a) if xi > b
            G[i, j] = 0.5 * (hi - a) ** 2 + (max(xi - b, 0.0) * (b - a))
    def pr(s):
        out = np.empty_like(s)
        for n, sv in enumerate(s):
            u = np.sqrt(sv)
            X, A0, B0 = xm[:, None], e[None, :-1], e[None, 1:]
            R = seg_int(u, X, A0, B0) + seg_int(u, X, -B0, -A0)
            # p_res(x_i) = sum_j q_j R_ij ;  p_f(x_i) = p_w - (2 pi / FcD) (x_i / (2 s) - sum_j q_j G_ij)
            A = np.zeros((nseg + 1, nseg + 1)); b = np.zeros(nseg + 1)
            A[:nseg, :nseg] = R - 2 * np.pi / FcD * G
            A[:nseg, nseg] = -1.0
            b[:nseg] = -2 * np.pi / FcD * xm / (2 * sv)
            A[nseg, :nseg] = dx; b[nseg] = 1.0 / (2 * sv)
            out[n] = np.linalg.solve(A, b)[nseg]
        return out
    return pr


def fracture_dd(k, S, xf, FcD, Cw, q, t):
    a, b, CD = scales(k, q, Cw, L=xf)
    pr = fracture_pr(FcD)
    return invert(lambda s: with_storage_skin(pr(s), s, CD, S), a * np.asarray(t)) / b


def dualpor_dd(k, S, Cw, omega, lam, t):
    a, b, CD = scales(k, Q, Cw)
    def pr(s):
        f = (omega * (1 - omega) * s + lam) / ((1 - omega) * s + lam)
        u = np.sqrt(s * f)
        return k0(u) / (s * u * k1(u))
    return invert(lambda s: with_storage_skin(pr(s), s, CD, S), a * np.asarray(t)) / b


def rmax_ft(k, t_end):
    """Distance beyond which images do not matter at the smallest Stehfest s of the record."""
    a, _, _ = scales(k)
    u = np.sqrt(LN2 / (a * t_end))
    return 45.0 / u * RW


if __name__ == "__main__":
    t0 = time.time()
    BASE = np.load(RESULTS / "base_cases.npz"); EX = np.load(RESULTS / "ext_cases.npz")
    an, out = {}, {}
    for name, k, S in (('homog_k10_S5', 10, 5), ('homog_k50_S2', 50, 2), ('homog_k200_S0', 200, 0)):
        an[name] = drawdown(images_pr(square_images(4921.26, rmax_ft(k, T[-1]))), k, S, T)
    an['fault_k50_S2'] = drawdown(images_pr([600.0]), 50, 2, T)
    an['comp_k50_10_S2'] = drawdown(composite_pr(50.0, 10.0, 300.0), 50, 2, T)
    an['channel'] = drawdown(images_pr(channel_images(2000.0, rmax_ft(50, T[-1]))), 50, 2, T)
    an['frac_inf'] = fracture_dd(2.0, 0.0, 100.0, 300.0, 2e-4, 100.0, T)
    an['frac_fin'] = fracture_dd(2.0, 0.0, 100.0, 1.0, 2e-4, 100.0, T)
    an['dualpor'] = dualpor_dd(50.0, 0.0, 0.001, 0.05, 2e-7, T)
    tp = 2000.0
    for name, base in (('bu_homog', images_pr(square_images(4921.26, rmax_ft(50, 2 * tp)))), ('bu_fault', images_pr([600.0]))):
        dt = EX[name + '_dt']
        f = lambda t: drawdown(base, 50, 2, t)
        an[name] = f(np.array([tp]))[0] - f(tp + dt) + f(dt)
    for name, a in an.items():
        sim = BASE[name] if name in BASE.files else EX[name]
        rel = np.abs(sim - a) / np.abs(a)
        out[name] = dict(max=float(rel.max()), max_after_0p01h=float(rel[(EX[name + '_dt'] if name.startswith('bu_') else T) >= 1e-2].max()),
                         median=float(np.median(rel)))
        print(f"{name:16s} max {rel.max()*100:6.2f}%  after 0.01 h {out[name]['max_after_0p01h']*100:6.2f}%  median {np.median(rel)*100:5.2f}%  [{time.time()-t0:.0f} s]", flush=True)
    json.dump(out, open(RESULTS / "analytic_check.json", "w"), indent=1)
    np.savez(RESULTS / "analytic_refs.npz", **an)
