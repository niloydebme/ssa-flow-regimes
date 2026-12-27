"""
Gauge noise, filters, the regime-model PELT baseline and the confirmation of detections.

- gauge noise models: white, AR(1), drift, quantisation, spikes
- prewhitening by an AR(1) filter. A filter y_j = x_j - rho x_{j-1} commutes with the shift, so a
  series that satisfies a linear recurrence keeps the same recurrence after filtering: every regime
  of Prop. 2.1 keeps its roots {1, e^{n h}}, and the null class of the detector is unchanged (Sec. 2.3).
- PELT with a regime-model cost: the cost of a segment is the smallest residual sum of squares of
  dp = a + b g(tau) over the regime library (g = tau, or e^{n tau} for n = 1, 1/2, 1/4, -1/2), the
  model class of Prop. 2.1 (Sec. 3.1).
- transition intervals of a record from its noise-free derivative.
- confirmation of a detection by the regime models (Sec. 2.3) and the Hampel filter.
"""
import numpy as np
from detect import REGIMES, noise_mad, _window_fits, _fit_window

RHO_AR = 0.8          # lag-one correlation of the AR(1) gauge noise (per sample)
DRIFT = 5.0           # drift at the end of the record, in units of sigma (linear in physical time)
QSTEP = 2.0           # quantisation step, in units of sigma (with white noise of sigma/2 before rounding)
SPIKE_P, SPIKE_A = 0.01, 10.0   # fraction of samples with a spike, and its size in units of sigma
KINDS = ('white', 'ar1', 'drift', 'quant', 'spike')


def gauge_noise(kind, x, sigma, t, rng):
    """Noisy record from the clean record x (sampled at times t) with noise scale sigma."""
    n = len(x)
    w = rng.standard_normal(n)
    if kind == 'white':
        return x + sigma * w
    if kind == 'ar1':
        e = np.empty(n); e[0] = w[0]
        s = np.sqrt(1 - RHO_AR ** 2)
        for j in range(1, n):
            e[j] = RHO_AR * e[j - 1] + s * w[j]
        return x + sigma * e
    if kind == 'drift':
        return x + sigma * w + DRIFT * sigma * (t - t[0]) / (t[-1] - t[0])
    if kind == 'quant':
        d = QSTEP * sigma
        return d * np.round((x + 0.5 * sigma * w) / d)
    if kind == 'spike':
        y = x + sigma * w
        k = rng.random(n) < SPIKE_P
        y[k] += SPIKE_A * sigma * rng.choice([-1.0, 1.0], k.sum())
        return y
    raise ValueError(kind)


def sg_residual(x, half=15):
    """Residual of a local quadratic fit (Savitzky-Golay, window 2 half + 1); the ends are dropped."""
    from scipy.signal import savgol_filter
    r = x - savgol_filter(x, 2 * half + 1, 2)
    return r[half:-half]


def _sg_response(rho, half=15):
    """Lag-one correlation and variance factor of the local-fit residual of unit AR(1) noise."""
    from scipy.signal import savgol_coeffs
    h = -savgol_coeffs(2 * half + 1, 2)
    h[half] += 1.0
    k = np.arange(-2 * half - 1, 2 * half + 2)
    g = rho ** np.abs(k)
    R = lambda m: sum(h[a] * h[b] * g[m + a - b + 2 * half + 1] for a in range(len(h)) for b in range(len(h)))
    return R(1) / R(0), R(0)


_RHO = np.linspace(0.0, 0.98, 50)
_TAB = None


def ar1_estimate(x):
    """
    Lag-one correlation and marginal standard deviation of the noise, from the local-fit residual,
    corrected for the part of the noise that the local fit removes (exact for AR(1) noise).
    """
    global _TAB
    if _TAB is None:
        _TAB = np.array([_sg_response(r) for r in _RHO])
    r = sg_residual(x)
    r = r - np.median(r)
    s = 1.4826 * np.median(np.abs(r))
    r1 = np.sum(r[1:] * r[:-1]) / np.sum(r * r)
    rho = float(np.interp(r1, _TAB[:, 0], _RHO))
    return rho, float(s / np.sqrt(np.interp(rho, _RHO, _TAB[:, 1])))


def prewhiten(x):
    """AR(1) prewhitening y_j = x_j - rho x_{j-1}; returns y, rho and the noise level."""
    rho, s = ar1_estimate(x)
    return x[1:] - rho * x[:-1], rho, s


# ── PELT with the regime-model cost ──────────────────────────────────────
def regime_pelt(tau, x, c_pen=3.0, min_size=12, sigma=None):
    """PELT with the regime-model cost and penalty c_pen sigma^2 ln n."""
    n = len(x)
    sig = noise_mad(x) if sigma is None else sigma
    beta = c_pen * max(sig, 1e-12) ** 2 * np.log(n)
    S = [_window_fits(tau, x, nn) for nn, _ in REGIMES]

    def costs(starts, b):                      # cost of the segments [s, b) for all s in starts
        starts = np.asarray(starts)
        ends = np.full(len(starts), b)
        best = np.full(len(starts), np.inf)
        for s in S:
            rms, _ = _fit_window(s, starts, ends)
            best = np.minimum(best, rms ** 2 * (b - starts))
        return best

    F = np.full(n + 1, np.inf); F[0] = -beta
    last = np.zeros(n + 1, int)
    cand = np.array([0])
    for t in range(min_size, n + 1):
        ok = t - cand >= min_size
        if not ok.any():
            continue
        c_ok = costs(cand[ok], t)
        v = F[cand[ok]] + c_ok + beta
        k = int(np.argmin(v))
        F[t], last[t] = v[k], cand[ok][k]
        keep = ~ok
        keep[ok] = F[cand[ok]] + c_ok <= F[t]
        cand = np.r_[cand[keep], t]
    cps, t = [], n
    while t > 0:
        s = last[t]
        if s > 0:
            cps.append(s)
        t = s
    return sorted(cps)


def calibrate_penalty(detect, null_fn, alpha=0.05, n_mc=200, seed=1, grid=(0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 25, 50, 100, 200, 400)):
    """Smallest penalty multiplier with a false-alarm rate per record at most alpha on the null."""
    rng = np.random.default_rng(seed)
    nulls = [null_fn(rng) for _ in range(n_mc)]
    for c in grid:
        rate = np.mean([len(detect(x, c)) > 0 for x in nulls])
        if rate <= alpha:
            return float(c), float(rate)
    return float(grid[-1]), float(rate)


# ── Ground truth ─────────────────────────────────────────────────────────
LIB = (0.0, 0.25, 0.5, 1.0)


def truth_intervals(tau, x_clean, lib=LIB, tol=0.1, min_dec=0.3, edge_dec=0.5):
    """
    Regime runs: the log-log slope of the noise-free derivative within tol of one of the exponents lib
    expected in the case, for at least min_dec decade. Transitions: the gaps between consecutive runs, plus a leading or trailing gap
    longer than edge_dec decade (a storage hump, or the fall of a build-up derivative at a boundary).
    Returns a list of (t_start, t_end) and the regime runs as (i0, i1, n).
    """
    d = np.abs(np.gradient(x_clean, tau))
    sl = np.gradient(np.log(np.maximum(d, 1e-300)), tau)
    lab = np.full(len(tau), -1)
    for k, v in enumerate(lib):
        lab[np.abs(sl - v) < tol] = k
    runs, i = [], 0
    while i < len(tau):
        j = i
        while j + 1 < len(tau) and lab[j + 1] == lab[i]:
            j += 1
        if lab[i] >= 0 and (tau[j] - tau[i]) / np.log(10) >= min_dec:
            runs.append((i, j, lib[lab[i]]))
        i = j + 1
    t = np.exp(tau)
    gaps = [(runs[k][1], runs[k + 1][0]) for k in range(len(runs) - 1)]
    if runs and (tau[runs[0][0]] - tau[0]) / np.log(10) > edge_dec:
        gaps.insert(0, (0, runs[0][0]))
    if runs and (tau[-1] - tau[runs[-1][1]]) / np.log(10) > edge_dec:
        gaps.append((runs[-1][1], len(tau) - 1))
    return [(t[a], t[b]) for a, b in gaps], runs


# ── Confirmation of a detection by the regime models ─────────────────────
def confirm(tau, x, detections, N=45, M=30, sigma=None, fit_factor=1.5, fit_floor=2e-3):
    """
    Keep a detection only if no single regime model dp = a + b g(tau) of the library fits the window
    of N samples before and M samples after it within the tolerance of identify2. A record of one
    regime, curved or not, is fitted by its own model everywhere, so every detection in it is removed
    and the false-alarm rate per record can only fall. A transition is kept unless one regime model
    fits across it within the noise, in which case the identification would not separate it either.
    """
    sig = noise_mad(x) if sigma is None else sigma
    S = [_window_fits(tau, x, nn) for nn, _ in REGIMES]
    keep = []
    for d in detections:
        a, b = max(0, d - N), min(len(x), d + M)
        tol = max(fit_factor * sig, fit_floor * (x[a:b].max() - x[a:b].min()))
        best = min(float(_fit_window(s, np.array([a]), np.array([b]))[0][0]) for s in S)
        if best >= tol:
            keep.append(d)
    return keep


# ── Despiking ────────────────────────────────────────────────────────────
def despike(x, k=5, t=5.0):
    """Hampel filter: an interior sample more than t noise standard deviations from the running median
    of 2k+1 samples is replaced by that median. On a monotone record the running median equals the
    centre sample, so the filter does not bias a noise-free regime. The noise scale is 1.4826 times the
    median absolute second difference over sqrt(6), which the trend does not inflate. The first and
    last k samples are left as they are."""
    x = np.asarray(x, float)
    W = np.lib.stride_tricks.sliding_window_view(x, 2 * k + 1)
    med = np.median(W, axis=1)
    s = 1.4826 * np.median(np.abs(np.diff(x, 2))) / np.sqrt(6.0)
    y = x.copy()
    r = x[k:-k] - med
    bad = np.abs(r) > t * s
    y[k:-k][bad] = med[bad]
    return y
