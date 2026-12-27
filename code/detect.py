"""
Detection and identification of flow regimes in a pressure change sampled uniformly in tau = ln t.

SSADetector2   SSA change-point test with the Gavish-Donoho rank, a median over window lengths
               and a threshold calibrated by Monte Carlo simulation on one semilog regime (Sec. 2.2).
identify2      window search for the longest stretch that one regime model fits, with the exponent
               from the recurrence root (Sec. 2.4).
bourdet_detect derivative picking on the Bourdet derivative (baseline, Sec. 3.1).
pelt_detect    PELT with a piecewise-linear cost in tau and a BIC penalty (baseline, Sec. 3.1).
score          hits, misses and false alarms against the transition intervals.
"""
import warnings
import numpy as np


def gd_rank(s, m, n):
    """Rank by the hard threshold of Gavish and Donoho (2014) for unknown noise."""
    beta = min(m, n) / max(m, n)
    omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
    return max(1, int(np.sum(s > omega * np.median(s))))


def hankel(x, L):
    """Trajectory matrix of x with L rows."""
    K = len(x) - L + 1
    return np.lib.stride_tricks.sliding_window_view(x, L)[:K].T


def ssa_statistic(x, L, N, M):
    """
    Statistic S_i(L) of Eq. (1) for base x[i:i+N] and test x[i+N:i+N+M]: residual energy of the
    test columns outside the base subspace over the residual energy of the base. Entry i + N of
    the returned array refers to the boundary between base and test.
    """
    out = np.full(len(x), np.nan)
    for n in range(len(x) - N - M + 1):
        Xb = hankel(x[n:n + N], L)
        U, s, _ = np.linalg.svd(Xb, full_matrices=False)
        r = min(gd_rank(s, *Xb.shape), L - 1)
        Ur = U[:, :r]
        nu = np.sum(s[r:] ** 2) / Xb.shape[1]
        Xt = hankel(x[n + N:n + N + M], L)
        Rt = Xt - Ur @ (Ur.T @ Xt)
        out[n + N] = np.sum(Rt ** 2) / Xt.shape[1] / max(nu, 1e-300)
    return out


def admissible_L(N, r_max=3):
    """Window lengths from 2 r_max + 1 to N/2."""
    return list(range(2 * r_max + 1, N // 2 + 1))


def _runs_to_points(idx, gap):
    """Group exceedance indices into runs separated by more than gap samples; return each run onset."""
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            runs.append(start); start = i
        prev = i
    runs.append(start)
    return runs


class SSADetector2:
    """
    Calibrated SSA detector. For each window length L the log statistic is standardised by its
    mean and standard deviation on null records, and the consensus Z_i is the median over L.
    The threshold is the 1 - alpha quantile of max Z_i on the null records, divided over the
    scales (N, M) and the directions of the scan.

    null_fn(rng) returns one null record. The default is a straight line in tau with white noise;
    a record with irregular sampling uses null records with the same sampling.
    """

    def __init__(self, n_total, scales=((30, 15),), two_sided=False, alpha=0.05, n_mc=200, seed=0,
                 Ls=None, direction=None, null_fn=None):
        self.scales = list(scales)
        self.two_sided = two_sided
        self.dirs = {'forward': [1], 'backward': [-1], 'both': [1, -1]}[direction] if direction else \
            ([1, -1] if two_sided else [1])
        rng = np.random.default_rng(seed)
        tau = np.linspace(0, 1, n_total)
        null = [null_fn(rng) if null_fn else 1.0 + 3.0 * tau + rng.standard_normal(n_total) * 1e-3
                for _ in range(n_mc)]
        # the null is symmetric in time, so the backward scan shares the calibration
        a_s = alpha / (len(self.scales) * len(self.dirs))
        self.cal = []
        for N, M in self.scales:
            Ls_ = admissible_L(N) if Ls is None else list(Ls)
            raw = {L: np.array([np.log(ssa_statistic(x, L, N, M)) for x in null]) for L in Ls_}
            cfg = dict(N=N, M=M, Ls=Ls_, mu={L: np.nanmean(raw[L]) for L in Ls_},
                       sd={L: np.nanstd(raw[L]) for L in Ls_})
            mx = [np.nanmax(self._series(cfg, {L: raw[L][i] for L in Ls_})) for i in range(n_mc)]
            cfg['thr'] = np.quantile(mx, 1 - a_s)
            self.cal.append(cfg)

    @staticmethod
    def _series(cfg, logs):
        """Consensus Z_i, the median over L of the standardised log statistic."""
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return np.nanmedian(np.array([(logs[L] - cfg['mu'][L]) / cfg['sd'][L] for L in cfg['Ls']]), axis=0)

    def consensus(self, x, cfg):
        """Z_i / z_alpha on x for one scale."""
        logs = {L: np.log(ssa_statistic(x, L, cfg['N'], cfg['M'])) for L in cfg['Ls']}
        return self._series(cfg, logs) / cfg['thr']

    def detect(self, x, gap=5):
        """Detections over scales and directions; points closer than gap + 10 samples are merged."""
        pts = []
        for direction in self.dirs:
            pts += self._detect_one(x[::direction], gap, reverse=direction < 0)
        merged = []
        for p in sorted(pts):
            if not merged or p - merged[-1] > gap + 10:
                merged.append(p)
        return merged

    def max_statistic(self, x):
        """Largest Z_i / z_alpha over positions, scales and directions."""
        return max(np.nanmax(self.consensus(x[::d], cfg)) for d in self.dirs for cfg in self.cal)

    def _detect_one(self, x, gap, reverse=False):
        """One detection per run above the threshold: the last minimum before the run, shifted by M."""
        n = len(x)
        pts = []
        for cfg in self.cal:
            s = self.consensus(x, cfg)
            for i in _runs_to_points(np.where(s > 1.0)[0], gap):
                while i - 1 >= 0 and np.isfinite(s[i - 1]) and s[i - 1] < s[i]:
                    i -= 1
                p = min(i + cfg['M'], n - 1)
                pts.append(n - 1 - p if reverse else p)
        return pts


def bourdet_derivative(tau, x, Lc=0.2):
    """Bourdet derivative d x / d tau with smoothing span Lc in log cycles."""
    Ln = Lc * np.log(10)
    d = np.full(len(x), np.nan)
    for i in range(len(x)):
        j1 = np.searchsorted(tau, tau[i] - Ln) - 1
        j2 = np.searchsorted(tau, tau[i] + Ln)
        if j1 < 0 or j2 >= len(x):
            continue
        a1, a2 = tau[i] - tau[j1], tau[j2] - tau[i]
        d1, d2 = (x[i] - x[j1]) / a1, (x[j2] - x[i]) / a2
        d[i] = (d1 * a2 + d2 * a1) / (a1 + a2)
    return d


def bourdet_detect(tau, x, Lc=0.2, flat_tol=0.2, min_len_dec=0.3, level_ratio=1.25):
    """
    Derivative picking: flat stretches of the Bourdet derivative over min_len_dec log cycles,
    with a change between two stretches whose levels differ by more than level_ratio, and at
    the start and end of the flat stretches.
    """
    d = bourdet_derivative(tau, x, Lc)
    ok = np.isfinite(d) & (d > 0)
    ld = np.full(len(x), np.nan); ld[ok] = np.log(d[ok])
    flat = np.abs(np.gradient(ld, tau)) < flat_tol
    min_len = int(min_len_dec * np.log(10) / (tau[1] - tau[0]))
    segs, i = [], 0
    while i < len(x):
        if flat[i]:
            j = i
            while j + 1 < len(x) and flat[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                segs.append((i, j, np.nanmedian(d[i:j + 1])))
            i = j + 1
        else:
            i += 1
    det = []
    if segs and segs[0][0] > min_len:
        det.append(segs[0][0])
    for (a1, b1, l1), (a2, b2, l2) in zip(segs[:-1], segs[1:]):
        if max(l1, l2) / min(l1, l2) > level_ratio:
            det.append((b1 + a2) // 2)
    if segs and len(x) - 1 - segs[-1][1] > min_len:
        det.append(segs[-1][1])
    return det, d


def noise_mad(x):
    """Noise level from the median absolute deviation of second differences."""
    d2 = np.diff(x, 2)
    return np.median(np.abs(d2 - np.median(d2))) / 0.6745 / np.sqrt(6)


def pelt_detect(tau, x, min_size=8, beta=None, c_pen=3.0):
    """PELT (Killick et al., 2012) with a linear cost in tau and penalty c_pen sigma^2 ln n."""
    n = len(x)
    if beta is None:
        beta = c_pen * max(noise_mad(x), 1e-12) ** 2 * np.log(n)
    c = np.cumsum
    S1, St, Stt = c(np.r_[0, np.ones(n)]), c(np.r_[0, tau]), c(np.r_[0, tau ** 2])
    Sx, Stx, Sxx = c(np.r_[0, x]), c(np.r_[0, tau * x]), c(np.r_[0, x ** 2])

    def cost(a, b):
        m = S1[b] - S1[a]; st = St[b] - St[a]; stt = Stt[b] - Stt[a]
        sx = Sx[b] - Sx[a]; stx = Stx[b] - Stx[a]; sxx = Sxx[b] - Sxx[a]
        det = m * stt - st ** 2
        if det <= 1e-14:
            return sxx - sx ** 2 / m
        bslope = (m * stx - st * sx) / det
        a0 = (sx - bslope * st) / m
        return sxx - 2 * a0 * sx - 2 * bslope * stx + a0 ** 2 * m + 2 * a0 * bslope * st + bslope ** 2 * stt

    F = np.full(n + 1, np.inf); F[0] = -beta
    last = np.zeros(n + 1, int)
    cand = [0]
    for t in range(min_size, n + 1):
        vals = [(F[s] + cost(s, t) + beta, s) for s in cand if t - s >= min_size]
        if not vals:
            continue
        F[t], last[t] = min(vals)
        cand = [s for s in cand if t - s < min_size or F[s] + cost(s, t) <= F[t]]
        cand.append(t)
    cps, t = [], n
    while t > 0:
        s = last[t]
        if s > 0:
            cps.append(s)
        t = s
    return sorted(cps)


def score(det_idx, tau, intervals, tol_dec=0.25):
    """
    Hits, misses and false alarms. A detection is a hit if it lies in a transition interval
    (t_start, t_end) widened by tol_dec log cycles; each interval counts once, and a repeated
    detection inside an interval already hit is not counted.
    """
    t = np.exp(tau)
    f = 10 ** tol_dec
    used, hits, fa = set(), 0, 0
    for i in det_idx:
        inside = [k for k, (a, b) in enumerate(intervals) if a / f <= t[i] <= b * f]
        new = [k for k in inside if k not in used]
        if new:
            used.add(new[0]); hits += 1
        elif not inside:
            fa += 1
    return hits, len(intervals) - hits, fa


REGIMES = [(0.0, 'radial'), (1.0, 'storage or pseudo-steady'), (0.5, 'linear'),
           (0.25, 'bilinear'), (-0.5, 'spherical')]


def exponent(x, h):
    """
    Exponent n of a single-regime window from the recurrence root. The first difference removes
    the constant of dp = a + b f(t) and leaves a rank-one series with root c = exp(n h); c is
    estimated by least-squares ESPRIT on the leading singular vector.
    """
    d = np.diff(x)
    L = max(2, len(d) // 2)
    U = np.linalg.svd(hankel(d, L), full_matrices=False)[0][:, :1]
    c = (np.linalg.pinv(U[:-1]) @ U[1:])[0, 0]
    return float(np.log(abs(c)) / h)


def _window_fits(tau, x, n):
    """Running sums for the least-squares fit of dp = a + b g on every window, g = tau or exp(n tau)."""
    g = tau - tau.mean() if n == 0.0 else np.exp(n * (tau - tau.mean()))
    xc = x - x.mean()
    c = lambda v: np.r_[0.0, np.cumsum(v)]
    return c(np.ones_like(g)), c(g), c(g * g), c(xc), c(xc * g), c(xc * xc), g


def _fit_window(S, i, j):
    """rms residual and slope b of the fit on the windows [i, j)."""
    S1, Sg, Sgg, Sx, Sxg, Sxx = (s[j] - s[i] for s in S[:6])
    det = S1 * Sgg - Sg * Sg
    b = (S1 * Sxg - Sg * Sx) / det
    a = (Sx - b * Sg) / S1
    res = Sxx - a * Sx - b * Sxg
    return np.sqrt(np.maximum(res, 0) / S1), b


def identify2(tau, x, detections, min_len=25, step=2, fit_factor=1.5, fit_floor=2e-3, tol=0.15,
              core_trim=0.25, min_decades=0.75, sigma=None):
    """
    Identification of Sec. 2.4. Between two detections the longest window that one regime model
    dp = a + b g(t) fits within max(fit_factor sigma, fit_floor range) is labelled (Eq. 3), and
    the search is repeated on the parts left on either side. A window is a transition if its
    exponent from the recurrence root differs from the model by more than tol or if it spans less
    than min_decades. The radial slope m' is fitted on the window without core_trim at each end.
    sigma is the noise of the original samples when the record has been resampled.
    """
    h = tau[1] - tau[0]
    sig = noise_mad(x) if sigma is None else sigma
    S = {n: _window_fits(tau, x, n) for n, _ in REGIMES}
    edges = [0] + sorted(detections) + [len(x)]
    out = []

    def search(a, b):
        if b - a < min_len:
            return
        tol_abs = max(fit_factor * sig, fit_floor * (x[a:b].max() - x[a:b].min()))
        for length in range(b - a, min_len - 1, -step):
            i = np.arange(a, b - length + 1)
            best = None
            for n, name in REGIMES:
                rms, slope = _fit_window(S[n], i, i + length)
                k = int(np.argmin(rms))
                if rms[k] < tol_abs and (best is None or rms[k] < best[0]):
                    best = (rms[k], int(i[k]), n, name, slope[k])
            if best is not None:
                rms, i0, n0, name, slope = best
                ne = exponent(x[i0:i0 + length], h)
                if abs(ne - n0) > tol or (tau[i0 + length - 1] - tau[i0]) / np.log(10) < min_decades:
                    name = 'transition'
                if name == 'radial' and core_trim > 0:
                    c = int(core_trim * length)
                    slope = np.polyfit(tau[i0 + c:i0 + length - c], x[i0 + c:i0 + length - c], 1)[0]
                out.append(dict(start=i0, end=i0 + length, n=ne, regime=name, rms=float(rms), noise=sig,
                                slope=float(slope) if name == 'radial' else None))
                search(a, i0); search(i0 + length, b)
                return

    for a, b in zip(edges[:-1], edges[1:]):
        search(a, b)
    return sorted(out, key=lambda s: s['start'])
