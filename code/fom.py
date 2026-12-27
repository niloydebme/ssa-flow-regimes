"""
Finite-volume simulator for single-well pressure transients (Sec. 3.1).

Single-phase, slightly compressible flow on a 2-D rectilinear grid of one layer, with two-point
fluxes, a Peaceman well with skin and wellbore storage

    C dp_w/dt = q_sf - q B,

where q is the surface rate of the schedule. With C = 0 the sandface rate equals q B. The well
pressure keeps evolving during shut-in. Field units: psia, mD, ft, cp, bbl, STB/d, hr. Time
stepping is implicit Euler on the output times.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ALPHA = 0.001127          # bbl/(d psi) per mD ft^2 / (ft cp)
BBL_FT3 = 5.614583        # ft^3 per bbl


class Grid:
    """Rectilinear grid of one layer with cell edges in ft; cell order i + nx j."""

    def __init__(self, x_edges, y_edges, h_ft):
        self.x_edges = np.asarray(x_edges, float)
        self.y_edges = np.asarray(y_edges, float)
        self.h = float(h_ft)
        self.dx = np.diff(self.x_edges)
        self.dy = np.diff(self.y_edges)
        self.nx, self.ny = len(self.dx), len(self.dy)
        self.n = self.nx * self.ny
        self.xc = 0.5 * (self.x_edges[1:] + self.x_edges[:-1])
        self.yc = 0.5 * (self.y_edges[1:] + self.y_edges[:-1])
        self.vol = (np.outer(self.dy, self.dx) * self.h).ravel()

    def cell(self, i, j):
        return i + self.nx * j

    def cell_at(self, x, y):
        i = int(np.searchsorted(self.x_edges, x) - 1)
        j = int(np.searchsorted(self.y_edges, y) - 1)
        return self.cell(i, j)


def refined_axis(length, center, d_min, growth=1.3, d_max=None, n_uniform=3):
    """
    Cell edges on [0, length] with a cell of width d_min centred on center and n_uniform further
    cells of that width on each side, as Peaceman's well index assumes, then widths growing
    geometrically by growth up to d_max.
    """
    if d_max is None:
        d_max = length / 10

    def side(extent):
        edges = list(d_min * np.arange(1, n_uniform + 1))
        pos, w = (edges[-1] if edges else 0.0), d_min * growth
        while pos + w < extent:
            pos += w
            edges.append(pos)
            w = min(w * growth, d_max)
        if extent - (edges[-1] if edges else 0.0) < 0.3 * w and edges:
            edges[-1] = extent
        else:
            edges.append(extent)
        return np.array(edges)

    left = side(center - d_min / 2)
    right = side(length - center - d_min / 2)
    e = np.r_[center - d_min / 2 - left[::-1], center - d_min / 2,
              center + d_min / 2, center + d_min / 2 + right]
    return np.unique(np.clip(e, 0, length))


class Reservoir:
    def __init__(self, grid, k_mD, phi, ct, mu, p_init):
        self.grid = grid
        self.k = np.broadcast_to(np.asarray(k_mD, float), (grid.n,)).copy()
        self.phi = np.broadcast_to(np.asarray(phi, float), (grid.n,)).copy()
        self.ct = float(ct)
        self.mu = float(mu)
        self.p_init = float(p_init)

    def faces(self):
        """Faces (a, b, T) with the harmonic transmissibility T in bbl/(d psi) cp."""
        g = self.grid
        k = self.k.reshape(g.ny, g.nx)
        A, B, T = [], [], []
        for j in range(g.ny):
            for i in range(g.nx - 1):
                t1 = k[j, i] * g.dy[j] * g.h / (0.5 * g.dx[i])
                t2 = k[j, i + 1] * g.dy[j] * g.h / (0.5 * g.dx[i + 1])
                A.append(g.cell(i, j)); B.append(g.cell(i + 1, j))
                T.append(ALPHA / (1 / t1 + 1 / t2))
        for j in range(g.ny - 1):
            for i in range(g.nx):
                t1 = k[j, i] * g.dx[i] * g.h / (0.5 * g.dy[j])
                t2 = k[j + 1, i] * g.dx[i] * g.h / (0.5 * g.dy[j + 1])
                A.append(g.cell(i, j)); B.append(g.cell(i, j + 1))
                T.append(ALPHA / (1 / t1 + 1 / t2))
        return np.array(A), np.array(B), np.array(T)

    def laplacian(self):
        """Matrix L with (L x)_a = sum over faces of T (x_a - x_b)."""
        a, b, t = self.faces()
        n = self.grid.n
        return sp.coo_matrix((np.r_[t, t, -t, -t], (np.r_[a, b, a, b], np.r_[a, b, b, a])),
                             shape=(n, n)).tocsr()

    def acc(self):
        """Accumulation coefficient V phi c_t in bbl/psi."""
        return self.grid.vol * self.phi * self.ct / BBL_FT3


class Well:
    def __init__(self, cell, rw_ft, skin, C_bbl_psi=0.0, B=1.0):
        self.cell = int(cell)
        self.rw = float(rw_ft)
        self.skin = float(skin)
        self.C = float(C_bbl_psi)
        self.B = float(B)

    def WI0(self, res):
        """Peaceman well index in bbl/(d psi) cp."""
        g = res.grid
        i, j = self.cell % g.nx, self.cell // g.nx
        r0 = 0.14 * np.sqrt(g.dx[i] ** 2 + g.dy[j] ** 2)
        return ALPHA * 2 * np.pi * res.k[self.cell] * g.h / (np.log(r0 / self.rw) + self.skin)


def log_times(t_start=1e-3, t_end=5000.0, n=350):
    return np.logspace(np.log10(t_start), np.log10(t_end), n)


def schedule(rates_STBd, t_change_hr=()):
    """Piecewise-constant surface rate q(t); the rate at the end of a step applies."""
    rates, tch = list(rates_STBd), list(t_change_hr)

    def q(t_hr):
        return rates[sum(t_hr > tc for tc in tch)]
    return q


def _startup_times(t_hr, n_startup):
    """Internal steps before the first output time, which are not reported."""
    return np.r_[np.logspace(np.log10(t_hr[0] * 1e-3), np.log10(t_hr[0]), n_startup + 1)[:-1], t_hr]


def simulate(res, well, t_hr, q_fn, n_startup=20):
    """
    Implicit Euler from a uniform initial pressure through the times t_hr. Returns t_hr, the well
    pressure p_w (psia) and the sandface rate q_sf (bbl/d).
    """
    n = res.grid.n
    L = res.laplacian() / res.mu
    m = res.acc()
    wi = well.WI0(res) / res.mu
    wc, C = well.cell, well.C
    sgn = -1.0 if C > 0 else 1.0
    p, pw = np.full(n, res.p_init), res.p_init
    t_prev = 0.0
    out_pw, out_q = [], []
    for it_t, t in enumerate(_startup_times(t_hr, n_startup)):
        dt = (t - t_prev) / 24.0
        qB = q_fn(t) * well.B
        qsf = wi * (p[wc] - pw)
        R = L @ (p - res.p_init)
        R[wc] += qsf
        Rw = (-qsf + qB) if C > 0 else (qsf - qB)
        rows, cols = [wc, wc, n, n], [wc, n, wc, n]
        vals = [wi, -wi, sgn * wi, (C / dt + wi) if C > 0 else -wi]
        J = sp.bmat([[sp.diags(m / dt) + L, None], [None, sp.csr_matrix((1, 1))]], format='csr') \
            + sp.csr_matrix((vals, (rows, cols)), shape=(n + 1, n + 1))
        x = np.r_[p, pw] + spla.spsolve(J.tocsc(), -np.r_[R, Rw])
        p, pw = x[:n], x[n]
        t_prev = t
        if it_t >= n_startup:
            out_pw.append(pw)
            out_q.append(wi * (p[wc] - pw))
    return dict(t_hr=np.asarray(t_hr, float), p_w=np.array(out_pw), q_sf=np.array(out_q))


def simulate_dual(res, well, t_hr, q_fn, omega, lam, n_startup=20):
    """
    Double porosity with pseudo-steady interporosity flow (Warren and Root, 1963). Each cell has a
    fissure pressure, connected to its neighbours by the transmissibilities of res, and a matrix
    pressure connected only to the fissure of the same cell. The storage V phi c_t is split
    omega : (1 - omega) between fissure and matrix, and the transfer coefficient is
    ALPHA lam k V / (r_w^2 mu). The well and its storage act on the fissure.
    """
    n = res.grid.n
    L = res.laplacian() / res.mu
    m = res.acc()
    mf, mm = omega * m, (1.0 - omega) * m
    T = ALPHA * lam * res.k * res.grid.vol / (well.rw ** 2 * res.mu)
    wi = well.WI0(res) / res.mu
    wc, C = well.cell, well.C
    pf, pm, pw = np.zeros(n), np.zeros(n), 0.0
    Td = sp.diags(T)
    ew = sp.csr_matrix(([1.0], ([wc], [0])), shape=(n, 1))
    t_prev, out = 0.0, []
    for it_t, t in enumerate(_startup_times(t_hr, n_startup)):
        dt = (t - t_prev) / 24.0
        qB = q_fn(t) * well.B
        Aff = sp.diags(mf / dt) + L + Td + wi * (ew @ ew.T)
        Amm = sp.diags(mm / dt) + Td
        Aww = sp.csr_matrix([[C / dt + wi]])
        A = sp.bmat([[Aff, -Td, -wi * ew], [-Td, Amm, None], [-wi * ew.T, None, Aww]], format='csc')
        x = spla.spsolve(A, np.r_[mf / dt * pf, mm / dt * pm, C / dt * pw - qB])
        pf, pm, pw = x[:n], x[n:2 * n], x[2 * n]
        t_prev = t
        if it_t >= n_startup:
            out.append(res.p_init + pw)
    return dict(t_hr=np.asarray(t_hr, float), p_w=np.array(out))
