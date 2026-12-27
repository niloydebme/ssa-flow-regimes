"""
Exponent of a regime from the recurrence root (Cor. 2.2): the estimator of the method
(detect.exponent, differenced series, rank one) against the root of a rank-two fit of the
undifferenced series. Writes data/results/exponent_check.json.
"""
import json
import numpy as np
from paths import RESULTS
from detect import hankel, exponent
from transitions import intervals

D = np.load(RESULTS / "base_cases.npz"); T = D['t_hr']; TAU = np.log(T); h = TAU[1] - TAU[0]
CASES = [c for c in D.files if c != 't_hr']
MP = {c: intervals(c, T, D[c])[1] for c in CASES}


def rank2(x):
    """Root of the rank-2 fit of the undifferenced series that is not the constant (the one farther from n = 0)."""
    L = len(x) // 2
    U = np.linalg.svd(hankel(x, L), full_matrices=False)[0][:, :2]
    n = np.log(np.abs(np.linalg.eigvals(np.linalg.pinv(U[:-1]) @ U[1:]))) / h
    return float(n[np.argmax(np.abs(n))])


def both(x):
    return [exponent(x, h), rank2(x)]


def stats(fn, x, sig, rng, n=40):
    e = np.array([fn(x + sig * rng.standard_normal(len(x))) for _ in range(n)])
    return dict(median=np.median(e, axis=0).tolist(), iqr=(np.percentile(e, 75, axis=0) - np.percentile(e, 25, axis=0)).tolist())


rng = np.random.default_rng(3)
tau = TAU[:60]
syn = {'radial': (0.0, 1.0 + 0.3 * tau), 'linear': (0.5, 2.0 + np.exp(0.5 * tau)), 'bilinear': (0.25, 2.0 + np.exp(0.25 * tau)),
       'spherical': (-0.5, 5.0 - np.exp(-0.5 * tau)), 'pseudo-steady': (1.0, 3.0 + 0.01 * np.exp(tau))}
out = {'columns': ['differenced rank 1', 'undifferenced rank 2'], 'synthetic_noise_rel_range': 1e-3, 'synthetic': {}, 'segments': {}}
for k, (n0, x) in syn.items():
    out['synthetic'][k] = dict(true=n0, noise_free=both(x), noisy=stats(both, x, 1e-3 * (x.max() - x.min()), rng))
segs = {'radial, homog_k50_S2, 1-100 hr': ('homog_k50_S2', 1, 100, 0.0),
        'pseudo-steady, homog_k200_S0, 1000-5000 hr': ('homog_k200_S0', 1000, 5000, 1.0),
        'second radial, fault_k50_S2, 150-5000 hr': ('fault_k50_S2', 150, 5000, 0.0),
        'outer radial, comp_k50_10_S2, 1000-5000 hr': ('comp_k50_10_S2', 1000, 5000, 0.0)}
for name, (c, a, b, n0) in segs.items():
    x = D[c][(T >= a) & (T <= b)]
    out['segments'][name] = dict(true=n0, noise_free=both(x), **{f'noise_{e}': stats(both, x, e * MP[c], rng) for e in (0.01, 0.05)})
json.dump(out, open(RESULTS / "exponent_check.json", "w"), indent=1)
for k, v in out['synthetic'].items():
    print(f"{k:14s} true {v['true']:5.2f}  free {np.round(v['noise_free'], 4)}  noisy {np.round(v['noisy']['median'], 4)}")
for k, v in out['segments'].items():
    print(f"{k:44s} free {np.round(v['noise_free'], 3)}  1% {np.round(v['noise_0.01']['median'], 3)}  5% {np.round(v['noise_0.05']['median'], 3)}  IQR5 {np.round(v['noise_0.05']['iqr'], 3)}")
