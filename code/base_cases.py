"""
Noise-free drawdowns of cases H1-H3, F and C (Table 1): 400 points uniform in ln t from 1e-3 to
5000 h. Writes data/results/base_cases.npz; the gauge noise is added in the studies.
"""
import time
import numpy as np
import fom
from fom import simulate, schedule, log_times

PHI, CT, MU, B, H, RW, P_INIT, C = 0.18, 12e-6, 1.2, 1.15, 150.0, 0.35, 4500.0, 0.003
Q = 800.0
T = log_times(1e-3, 5000.0, 400)
from paths import RESULTS as OUT

def closed_square(k, S):
    L = 4921.26
    e = fom.refined_axis(L, L/2, 2.0, 1.25, 98.4252)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, k, PHI, CT, MU, P_INIT)
    return res, fom.Well(g.cell_at(L/2, L/2), RW, S, C, B)

def fault(k, S, d_fault=300.0):
    """Sealing fault d_fault ft east of the well, in a large reservoir."""
    L = 20000.0
    ex = fom.refined_axis(L, L/2, 2.0, 1.25, 400.0)
    # a cell edge on the fault line and a barrier column 2 ft wide
    xf = L/2 + d_fault
    ex = np.unique(np.r_[ex, xf, xf + 2.0])
    ey = fom.refined_axis(L, L/2, 2.0, 1.25, 400.0)
    g = fom.Grid(ex, ey, H)
    kk = np.full(g.n, float(k))
    i_bar = int(np.searchsorted(ex, xf + 1e-6) - 1)
    for j in range(g.ny):
        kk[g.cell(i_bar, j)] = 1e-7
    res = fom.Reservoir(g, kk, PHI, CT, MU, P_INIT)
    return res, fom.Well(g.cell_at(L/2, L/2), RW, S, C, B)

def composite(k_in, k_out, S, r_in=300.0):
    """Radial composite: inner region k_in within r_in, outer k_out."""
    L = 20000.0
    e = fom.refined_axis(L, L/2, 2.0, 1.2, 300.0)
    g = fom.Grid(e, e, H)
    X, Y = np.meshgrid(g.xc - L/2, g.yc - L/2)
    r = np.sqrt(X**2 + Y**2).ravel()
    kk = np.where(r <= r_in, k_in, k_out).astype(float)
    res = fom.Reservoir(g, kk, PHI, CT, MU, P_INIT)
    return res, fom.Well(g.cell_at(L/2, L/2), RW, S, C, B)

CASES = {
    'homog_k10_S5':   (closed_square, (10.0, 5.0), 10.0),
    'homog_k50_S2':   (closed_square, (50.0, 2.0), 50.0),
    'homog_k200_S0':  (closed_square, (200.0, 0.0), 200.0),
    'fault_k50_S2':   (fault,         (50.0, 2.0), 50.0),
    'comp_k50_10_S2': (composite,     (50.0, 10.0, 2.0), 50.0),
}

if __name__ == "__main__":
    store = {'t_hr': T}
    for name, (fn, args, k_well) in CASES.items():
        res, well = fn(*args)
        t0 = time.time()
        dp = P_INIT - simulate(res, well, T, schedule([Q]))['p_w']
        store[name] = dp
        mprime = 70.6 * Q * B * MU / (k_well * H)
        print(f"  {name:16s} cells={res.grid.n:6d}  dp(1 hr)={dp[np.argmin(abs(T-1))]:7.1f}  dp(end)={dp[-1]:8.1f} psi"
              f"  m'={mprime:5.2f}  [{time.time()-t0:.0f} s]", flush=True)
    np.savez(OUT / "base_cases.npz", **store)
    print("saved", OUT / "base_cases.npz")
