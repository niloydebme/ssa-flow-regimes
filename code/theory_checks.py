"""
Numerical checks of the theory of Sec. 2 (Fig. 3).

1. Finite rank: each classical flow regime, sampled uniformly in tau = ln t,
   is a series of rank <= 2 (Hankel singular values).
2. Regime identification: the LRR roots of a rank-2 SSA fit of a segment are
   {1, exp(n h)}, so the derivative exponent n follows from the roots
   (ESPRIT); synthetic regimes and segments of cases H1-C.
3. Null calibration: false-alarm rate of the calibrated detector under nulls
   other than the calibration null (slope, noise level, power-law regimes).
4. Window length: detection with single window lengths against the median
   consensus over the admissible range.
5. Asymmetry: forward-only, backward-only and two-sided detection, per transition.
"""
import json, time
import numpy as np
from paths import RESULTS
from detect import SSADetector2, hankel, score
from transitions import intervals
from progress import Progress

D = np.load(RESULTS / "base_cases.npz"); T = D['t_hr']; TAU = np.log(T); h = TAU[1] - TAU[0]
CASES = [c for c in D.files if c != 't_hr']
TRUTH = {c: intervals(c, T, D[c]) for c in CASES}
F = 10 ** 0.25
out = {}
bar = Progress('theory checks', 7 + 5 + 7 + 8 + 3)

# 1. finite rank
tau = TAU[:60]                                        # one decade of samples
regimes = {
    'radial: a + b ln t':            1.0 + 0.3 * tau,
    'storage: b t':                  np.exp(tau),
    'linear: a + b t^1/2':           2.0 + np.exp(0.5 * tau),
    'bilinear: a + b t^1/4':         2.0 + np.exp(0.25 * tau),
    'spherical: a - b t^-1/2':       5.0 - np.exp(-0.5 * tau),
    'pseudo-steady: a + b t':        3.0 + 0.01 * np.exp(tau),
    'transition (not a regime)':     np.log1p(np.exp(tau - tau.mean())) + 0.2 * np.tanh(tau - tau.mean()),
}
rk = {}
print("1. Hankel singular values s_k / s_1 (L = 20, one decade):")
for name, x in regimes.items():
    s = np.linalg.svd(hankel(x, 20), compute_uv=False); s = s / s[0]
    rk[name] = s[:5].tolist()
    print(f"   {name:28s} " + "  ".join(f"{v:.1e}" for v in s[:5]), flush=True)
    bar.step(note=name)
out['finite_rank'] = rk

# 2. regime identification by LRR roots (ESPRIT, r = 2)
def exponents(x, r=2):
    L = len(x) // 2
    U = np.linalg.svd(hankel(x, L), full_matrices=False)[0][:, :r]
    roots = np.linalg.eigvals(np.linalg.pinv(U[:-1]) @ U[1:])
    n_hat = np.sort(np.log(np.abs(roots)) / h)
    return n_hat

print("2. exponents n from LRR roots (pair; the constant gives 0):")
syn = {'radial (0, 0)': regimes['radial: a + b ln t'], 'linear (0, 1/2)': regimes['linear: a + b t^1/2'],
       'bilinear (0, 1/4)': regimes['bilinear: a + b t^1/4'], 'spherical (-1/2, 0)': regimes['spherical: a - b t^-1/2'],
       'pseudo-steady (0, 1)': regimes['pseudo-steady: a + b t']}
rng = np.random.default_rng(3)
res2 = {}
for name, x in syn.items():
    e0 = exponents(x)
    rel = 1e-3 * (x.max() - x.min())
    en = np.array([exponents(x + rel * rng.standard_normal(len(x))) for _ in range(40)])
    res2[name] = dict(noise_free=e0.tolist(), noisy_median=np.median(en, axis=0).tolist())
    print(f"   {name:22s} noise-free {np.round(e0, 3)}   noise 0.1% of range: median {np.round(np.median(en, axis=0), 3)}", flush=True)
bar.step(note="synthetic exponents")
segs = {'radial, homog_k50_S2, 1-100 hr': ('homog_k50_S2', 1, 100),
        'pseudo-steady, homog_k200_S0, 1000-5000 hr': ('homog_k200_S0', 1000, 5000),
        'second radial, fault_k50_S2, 150-5000 hr': ('fault_k50_S2', 150, 5000),
        'outer radial, comp_k50_10_S2, 1000-5000 hr': ('comp_k50_10_S2', 1000, 5000)}
mp = {c: TRUTH[c][1] for c in CASES}
for name, (c, a, b) in segs.items():
    sel = (T >= a) & (T <= b); x = D[c][sel]
    row = {'noise_free': exponents(x).tolist()}
    for nl in (0.01, 0.05):
        en = np.array([exponents(x + nl * mp[c] * rng.standard_normal(len(x))) for _ in range(40)])
        row[f'noise_{nl}'] = dict(median=np.median(en, axis=0).tolist(), iqr=(np.percentile(en, 75, axis=0) - np.percentile(en, 25, axis=0)).tolist())
    res2[name] = row
    print(f"   {name:44s} noise-free {np.round(row['noise_free'], 3)}   1%: {np.round(row['noise_0.01']['median'], 3)}"
          f"   5%: {np.round(row['noise_0.05']['median'], 3)} (IQR {np.round(row['noise_0.05']['iqr'], 3)})", flush=True)
    bar.step(note=name)
out['exponents'] = res2

# 3. null calibration under other nulls
t0 = time.time()
det = SSADetector2(len(T), scales=[(45, 30)], two_sided=True, n_mc=200)
print(f"3. detector calibrated [{time.time()-t0:.0f} s]; false-alarm rate per record (target 0.05):", flush=True)
bar.step(note="calibration")
u = np.linspace(0, 1, len(T)); tt = TAU - TAU[-1]
nulls = {
    'line, slope 3, noise 1e-3 (calibration null)': (lambda: 1 + 3 * u, 1e-3),
    'line, slope 0.3, noise 1e-3':                  (lambda: 1 + 0.3 * u, 1e-3),
    'line, slope 3, noise 1e-2':                    (lambda: 1 + 3 * u, 1e-2),
    'line, slope 3, noise 1e-4':                    (lambda: 1 + 3 * u, 1e-4),
    'linear flow, a + b t^1/2':                     (lambda: 1 + np.exp(0.5 * tt), 1e-3),
    'pseudo-steady, a + b t':                       (lambda: 1 + np.exp(tt), 1e-3),
}
res3 = {}
for name, (fn, nl) in nulls.items():
    x0 = fn(); rngn = np.random.default_rng(17)
    rng_rel = nl * (x0.max() - x0.min()) / 3.0         # same noise-to-range ratio convention as the calibration null
    ms = [det.max_statistic(x0 + rng_rel * rngn.standard_normal(len(x0))) for _ in range(50)]
    res3[name] = float(np.mean(np.array(ms) > 1.0))
    print(f"   {name:46s} {res3[name]:.2f}", flush=True)
    bar.step(note=name)
out['null_fa'] = res3

# 4. window length: single L against the consensus
rngw = np.random.default_rng(11)
recs = [(c, nl, D[c] + rngw.standard_normal(len(T)) * nl * mp[c]) for c in CASES for nl in (0.02, 0.05) for _ in range(8)]
def evaluate(dt):
    agg = np.zeros(4)
    for c, nl, x in recs:
        d_ = dt.detect(x); iv = TRUTH[c][0]
        h_, mi, fa = score(d_, TAU, iv)
        tdet = T[d_] if len(d_) else np.array([])
        (a1, b1), (a2, b2) = iv
        ok = np.any((tdet >= a1 / F) & (tdet <= b1 * F)) and np.any((tdet >= a2 / F) & (tdet <= b2 * F)) and not np.any((tdet > b1 * F) & (tdet < a2 / F))
        agg += [h_ / 2, fa, ok, 1]
    return (agg[:3] / agg[3]).tolist()
res4 = {}
print("4. window length (two-sided, N45 M30; 80 records at 2 and 5 % noise): hit rate / FA per record / window recovered", flush=True)
for L in [7, 10, 13, 16, 19, 22]:
    res4[f'L={L}'] = evaluate(SSADetector2(len(T), scales=[(45, 30)], two_sided=True, n_mc=100, Ls=[L]))
    print(f"   single L = {L:2d}: {res4[f'L={L}'][0]:.2f} / {res4[f'L={L}'][1]:.2f} / {res4[f'L={L}'][2]:.2f}", flush=True)
    bar.step(note=f"L={L}")
res4['consensus'] = evaluate(SSADetector2(len(T), scales=[(45, 30)], two_sided=True, n_mc=100))
print(f"   consensus L = 7..22: {res4['consensus'][0]:.2f} / {res4['consensus'][1]:.2f} / {res4['consensus'][2]:.2f}", flush=True)
bar.step(note="consensus")
out['window'] = res4

# 5. asymmetry per transition
res5 = {}
print("5. hit rate per transition at 2 % noise (40 records): transition 1 (storage to radial) / transition 2 (radial to late)", flush=True)
recs2 = [(c, x) for c, nl, x in recs if nl == 0.02]
for direction in ('forward', 'backward', 'both'):
    dt = SSADetector2(len(T), scales=[(45, 30)], direction=direction, n_mc=100)
    hits = np.zeros(2); n_ = 0
    for c, x in recs2:
        tdet = T[dt.detect(x)]
        for k_, (a, b) in enumerate(TRUTH[c][0]):
            hits[k_] += np.any((tdet >= a / F) & (tdet <= b * F))
        n_ += 1
    res5[direction] = (hits / n_).tolist()
    print(f"   {direction:8s}: {res5[direction][0]:.2f} / {res5[direction][1]:.2f}", flush=True)
    bar.step(note=direction)
out['asymmetry'] = res5
json.dump(out, open(RESULTS / "theory_checks.json", "w"), indent=1, default=float)
print("done")
