"""
Cases CH, FI, FF, DP, BH and BF of Table 1.

- frac_inf  : vertical fracture of high conductivity (F_cD = 300, x_f = 100 ft), linear flow then radial flow
- frac_fin  : vertical fracture of low conductivity (F_cD = 1), bilinear flow then radial flow
- channel   : well in the middle of a channel 2000 ft wide, radial flow then linear flow
- dualpor   : double porosity, pseudo-steady interporosity flow (Warren and Root), finite volume with a
              matrix node per cell (fom.simulate_dual)
- bu_homog  : build-up after 2000 h of production, closed square of homog_k50_S2
- bu_fault  : build-up after 2000 h of production, sealing fault of fault_k50_S2

Drawdowns: 400 points uniform in ln t from 1e-3 to 5000 h, as H1-C. Build-ups: 400 points uniform in
ln dt from 1e-3 to 2000 h; the analysis axis is ln t_e, t_e = t_p dt/(t_p + dt) (superposition time
for one rate). Writes data/results/ext_cases.npz with the time axis of each case and m'.
"""
import time
import numpy as np
import fom
from fom import simulate, schedule, log_times
from analytic import stehfest, dimensionless
from scipy.special import k0, k1
from base_cases import closed_square, fault, PHI, CT, MU, B, H, RW, P_INIT, C, Q, T

from paths import RESULTS
OUT = RESULTS / "ext_cases.npz"


def mprime(k, q):
    return 70.6 * q * B * MU / (k * H)


def fractured(k, S, xf, FcD, Cw, wf=0.5, phi_frac=0.01):
    """Vertical fracture along x through the well, half-length xf, width wf, k_f wf = F_cD k xf.
    The fracture cells keep phi_frac times the matrix porosity, so the fracture stores almost no fluid,
    as in the model of Cinco-Ley and Samaniego (1981) against which analytic_check.py compares it."""
    L = 12000.0
    dx = 5.0
    ex = fom.refined_axis(L, L / 2, dx, 1.2, 400.0, n_uniform=int(round(xf / dx)) + 4)
    ey = fom.refined_axis(L, L / 2, wf, 1.3, 400.0, n_uniform=1)
    g = fom.Grid(ex, ey, H)
    kk = np.full(g.n, float(k))
    jf = int(np.searchsorted(ey, L / 2) - 1)
    kf = FcD * k * xf / wf
    for i in range(g.nx):
        if abs(g.xc[i] - L / 2) <= xf:
            kk[g.cell(i, jf)] = kf
    phi = np.where(kk > k, PHI * phi_frac, PHI)
    res = fom.Reservoir(g, kk, phi, CT, MU, P_INIT)
    return res, fom.Well(g.cell_at(L / 2, L / 2), RW, S, Cw, B)


def dualpor_grid(k, S, Cw, L=40000.0, d_min=2.0, growth=1.25, d_max=400.0):
    """Square reservoir with the well at the centre for the double-porosity case."""
    e = fom.refined_axis(L, L / 2, d_min, growth, d_max)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, float(k), PHI, CT, MU, P_INIT)
    return res, fom.Well(g.cell_at(L / 2, L / 2), RW, S, Cw, B)


def channel(k, S, W=2000.0):
    """Well in the middle of a channel of width W between two sealing boundaries (the grid edges)."""
    Lx = 40000.0
    ex = fom.refined_axis(Lx, Lx / 2, 2.0, 1.25, 400.0)
    ey = fom.refined_axis(W, W / 2, 2.0, 1.25, 50.0)
    g = fom.Grid(ex, ey, H)
    res = fom.Reservoir(g, float(k), PHI, CT, MU, P_INIT)
    return res, fom.Well(g.cell_at(Lx / 2, W / 2), RW, S, C, B)


def dualpor_dp(t, k, S, Cw, omega, lam, q):
    """Warren-Root double porosity, infinite acting, storage and skin; dp in psi."""
    a, b, CD = dimensionless(k, PHI, MU, CT, RW, H, q, B, Cw)

    def F(s):
        f = (omega * (1 - omega) * s + lam) / ((1 - omega) * s + lam)
        u = np.sqrt(s * f)
        num = k0(u) + S * u * k1(u)
        return num / (s * (u * k1(u) + CD * s * num))
    return stehfest(F, a * np.asarray(t), N=12) / b


def buildup(make, args, tp=2000.0, n=400):
    """Build-up after tp hours at rate Q. Returns dt, t_e and dp = p_w(dt) - p_w(tp)."""
    res, well = make(*args)
    dt = log_times(1e-3, tp, n)
    t = np.r_[log_times(1e-3, tp, 120)[:-1], tp, tp + dt]
    out = simulate(res, well, t, schedule([Q, 0.0], [tp]))
    pw = out['p_w']
    i0 = 119                                      # index of t_p in t
    return dt, tp * dt / (tp + dt), pw[i0 + 1:] - pw[i0]


if __name__ == "__main__":
    store = {}
    q_fr = 100.0
    t0 = time.time()
    for name, args in (('frac_inf', (2.0, 0.0, 100.0, 300.0, 2e-4)), ('frac_fin', (2.0, 0.0, 100.0, 1.0, 2e-4))):
        res, well = fractured(*args)
        dp = P_INIT - simulate(res, well, T, schedule([q_fr]))['p_w']
        store[name] = dp; store[name + '_t'] = T; store[name + '_m'] = mprime(args[0], q_fr)
        print(f"  {name:9s} cells={res.grid.n:6d} dp(end)={dp[-1]:8.1f} psi  m'={mprime(args[0], q_fr):.2f}  [{time.time() - t0:.0f} s]", flush=True)
    res, well = channel(50.0, 2.0)
    dp = P_INIT - simulate(res, well, T, schedule([Q]))['p_w']
    store['channel'] = dp; store['channel_t'] = T; store['channel_m'] = mprime(50.0, Q)
    print(f"  channel   cells={res.grid.n:6d} dp(end)={dp[-1]:8.1f} psi  [{time.time() - t0:.0f} s]", flush=True)
    res, well = dualpor_grid(50.0, 0.0, 0.001)
    dp = P_INIT - fom.simulate_dual(res, well, T, schedule([Q]), 0.05, 2e-7)['p_w']
    store['dualpor'] = dp; store['dualpor_t'] = T; store['dualpor_m'] = mprime(50.0, Q)
    print(f"  dualpor   dp(end)={dp[-1]:8.1f} psi", flush=True)
    for name, make, args in (('bu_homog', closed_square, (50.0, 2.0)), ('bu_fault', fault, (50.0, 2.0))):
        dt, te, dp = buildup(make, args)
        store[name] = dp; store[name + '_t'] = te; store[name + '_dt'] = dt; store[name + '_m'] = mprime(50.0, Q)
        print(f"  {name:9s} dp(end)={dp[-1]:8.1f} psi  [{time.time() - t0:.0f} s]", flush=True)
    np.savez(OUT, **store)
    print("saved", OUT)
