"""
Detectability of a transition (Prop. 2.7, Eq. 2).

With white noise of standard deviation sigma, the expected energies in the statistic of Eq. (1) are, per
column, the noise-free energy plus (L - r) sigma^2 for the part outside a rank-r subspace, so
    S_i(L) ~ (E_t + (L - r) sigma^2) / (E_b + (L - r) sigma^2),
with E_t the energy of the noise-free test columns outside the noise-free base subspace and E_b the
noise-free residual energy of the base (zero inside a regime when r covers the regime). Standardised and combined over L as in
the detector, this gives a deterministic statistic Z_i(sigma). The rank r is the number of noise-free
singular values above the edge of the noise spectrum, sigma (sqrt(L) + sqrt(K)). A transition is predicted to be detected
when max Z_i over the positions around it exceeds the threshold, in either direction; this defines a
critical noise level sigma* per transition (bisection). The prediction is checked against the noisy
detector at eps = sigma/m' from 0.003 to 0.3, 20 records per level, for every transition of the 11 cases.
Writes data/results/detectability.json.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, pickle, time
import numpy as np
from paths import RESULTS
from detect import hankel
import ext_study as E

WORKERS = 6
NREC = 20
EPS = (0.003, 0.006, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)
R_MAX = 3
W_DEC = 0.25
CAL = None


def energies(x, N, M, L):
    """
    Noise-free singular values of the base and, for r = 1..R_MAX, the energies E_t (test columns outside
    the rank-r base subspace) and E_b (base residual) for every base position.
    """
    n = len(x)
    out = dict(s=[], Et=[], Eb=[], K=N - L + 1)
    for i in range(n - N - M + 1):
        Xb = hankel(x[i:i + N], L)
        U, s, _ = np.linalg.svd(Xb, full_matrices=False)
        Xt = hankel(x[i + N:i + N + M], L)
        et, eb = [], []
        for r in range(1, R_MAX + 1):
            P = Xt - U[:, :r] @ (U[:, :r].T @ Xt)
            et.append(np.sum(P ** 2) / Xt.shape[1])
            eb.append(np.sum(s[r:] ** 2) / Xb.shape[1])
        out['s'].append(s[:R_MAX + 1]); out['Et'].append(et); out['Eb'].append(eb)
    return {k: np.array(v) if k != 'K' else v for k, v in out.items()}


def zstat(En, cfg, sigma):
    """
    Deterministic standardised statistic. The rank is the number of noise-free singular values of the
    base above the edge of the noise spectrum, sigma (sqrt(L) + sqrt(K)), at least one, as the hard
    threshold of the detector would find it.
    """
    zs = []
    for L in cfg['Ls']:
        e = En[L]
        edge = sigma * (np.sqrt(L) + np.sqrt(e['K']))
        r = np.clip((e['s'] > edge).sum(axis=1), 1, R_MAX)
        idx = np.arange(len(r))
        Et, Eb = e['Et'][idx, r - 1], e['Eb'][idx, r - 1]
        lnS = np.log((Et + (L - r) * sigma ** 2) / (Eb + (L - r) * sigma ** 2))
        zs.append((lnS - cfg['mu'][L]) / cfg['sd'][L])
    return np.median(np.array(zs), axis=0)


def positions(tau, iv, N, M, reverse):
    """Base positions whose change point (test start) falls in a widened transition interval."""
    t = np.exp(tau); f = 10 ** W_DEC; n = len(tau)
    out = []
    for a, b in iv:
        idx = np.where((t >= a / f) & (t <= b * f))[0]
        if reverse:
            idx = n - 1 - idx
        pos = idx - N
        out.append(pos[(pos >= 0) & (pos <= n - N - M)])
    return out


def critical(name):
    c = E.case(name); tau = c['tau']; x0 = c['grid'](c['x'])
    cfg = CAL[('ssa', c['samp'])].cal[0]
    N, M = cfg['N'], cfg['M']
    zmax = []
    for rev in (False, True):
        xx = x0[::-1] if rev else x0
        En = {L: energies(xx, N, M, L) for L in cfg['Ls']}
        pos = positions(tau, c['iv'], N, M, rev)
        zmax.append(lambda s, En=En, pos=pos: [np.max(zstat(En, cfg, s)[p]) if len(p) else -np.inf for p in pos])
    thr = cfg['thr']
    out = []
    for k in range(len(c['iv'])):
        f = lambda s: max(z(s)[k] for z in zmax) - thr
        lo, hi = 1e-6 * c['m'], 10.0 * c['m']
        if f(lo) < 0:
            out.append(0.0); continue
        if f(hi) > 0:
            out.append(np.inf); continue
        for _ in range(50):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        out.append(float(np.sqrt(lo * hi) / c['m']))
    return out


def empirical(args):
    name, eps = args
    c = E.case(name); tau = c['tau']; t = np.exp(tau); f = 10 ** W_DEC
    det = CAL[('ssa', c['samp'])]
    rng = np.random.default_rng([2031, E.CASE_NAMES.index(name), EPS.index(eps)])
    hits = np.zeros(len(c['iv']))
    for _ in range(NREC):
        x = c['grid'](c['x'] + eps * c['m'] * rng.standard_normal(E.N))
        d = det.detect(x)
        for k, (a, b) in enumerate(c['iv']):
            hits[k] += any(a / f <= t[i] <= b * f for i in d)
    return f"{name}|{eps}", (hits / NREC).tolist()


def _init():
    global CAL
    CAL = pickle.load(open(E.OUTD / "cal.pkl", "rb"))


if __name__ == "__main__":
    from multiprocessing import Pool
    from progress import Progress
    jobs = [(n, e) for n in E.CASE_NAMES for e in EPS]
    bar = Progress('detectability', len(E.CASE_NAMES) + len(jobs))
    t0 = time.time()
    out = dict(eps=EPS, critical={}, hit={}, intervals={n: E.case(n)['iv'] for n in E.CASE_NAMES})
    with Pool(WORKERS, initializer=_init) as p:
        for n, cr in zip(E.CASE_NAMES, p.imap(critical, E.CASE_NAMES)):
            out['critical'][n] = cr; bar.step(note=f"critical {n}")
            print(f"critical eps* {n:16s} " + "  ".join(f"{v:.4f}" for v in cr) + f"  [{time.time() - t0:.0f} s]", flush=True)
        for key, h in p.imap_unordered(empirical, jobs):
            out['hit'][key] = h; bar.step(note=key)
            print(f"{key:26s} " + "  ".join(f"{v:.2f}" for v in h) + f"  [{time.time() - t0:.0f} s]", flush=True)
    json.dump(out, open(RESULTS / "detectability.json", "w"), indent=1, default=float)
    # agreement: predicted detected (eps < eps*) against observed hit rate
    agree = []
    for n in E.CASE_NAMES:
        for e in EPS:
            for k, es in enumerate(out['critical'][n]):
                agree.append(((e < es), out['hit'][f"{n}|{e}"][k]))
    a = np.array(agree, float)
    print(f"predicted detected: mean hit rate {a[a[:, 0] == 1, 1].mean():.2f} ({int(a[:, 0].sum())} cases); "
          f"predicted missed: mean hit rate {a[a[:, 0] == 0, 1].mean():.2f} ({int((1 - a[:, 0]).sum())} cases)", flush=True)
    print("done", flush=True)
