"""
Synthetic copies of the acidised-well buildup (Sec. 4): is its false radial label an effect of the
sparse table or of the method?

The copy is computed from the published interpretation (kh, C, S) with the reservoir data printed in
the source (header of the data file), by superposition of the analytic drawdown with storage and skin
(Agarwal et al., 1970) over the rate history. Its true kh is therefore the published one.

White noise at the level measured on the real record (noise_mad of the late samples) is added, and the
values are rounded to the printed resolution. Each analogue is sampled two ways:
  table : at the tabulated times of the real test (sparse early in log time),
  dense : 400 points uniform in ln(dt) over the same range.
Both go through the pipeline of field_tests.py (superposition time, uniform grid at the late-sample
density, calibration on 300 nulls with the same sampling, two-sided detector, identify2), with the
shortest regime window at 0.2 and 0.75 decade. Per record: a radial window within 10% of the true kh
(correct), a radial window off by more than 10% (spurious), or no radial window.

Run:  python sparse_analog.py [--dry]      Writes data/results/sparse_analog.json.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, re, time
import numpy as np
from multiprocessing import Pool
from scipy.special import k0, k1
from analytic import stehfest
from detect import SSADetector2, identify2, noise_mad
from field_tests import TESTS, superposition, FD
from paths import RESULTS

NREC = 40
WORKERS = 6
KH_TOL = 0.10
EXTRA = {'Bourdet 1983, Example 2': dict(C=7.3e-2)}   # published wellbore storage


def header_params(file):
    head = open(FD / file).readline()
    get = lambda key: float(re.search(rf'\b{key}\s*=\s*(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', head).group(1))
    return dict(phi=get('phi'), ct=get('ct'), rw=get('rw'), h=get('h'))


def unit_drawdown(t, kh, S, C, mu, B, phi, ct, rw, h, omega=None, lam=None):
    """Drawdown per STB/D (psi), infinite acting, with storage and skin; double porosity if omega is given."""
    k = kh / h
    if S < 0 and omega is None:     # negative skin: effective wellbore radius rw exp(-S)
        rw, S = rw * np.exp(-S), 0.0
    a = 0.0002637 * k / (phi * mu * ct * rw ** 2)
    b = k * h / (141.2 * B * mu)                      # pD per psi at q = 1 STB/D
    CD = 0.8936 * C / (phi * ct * h * rw ** 2)

    def F(s):
        f = 1.0 if omega is None else (omega * (1 - omega) * s + lam) / ((1 - omega) * s + lam)
        u = np.sqrt(s * f)
        num = k0(u) + S * u * k1(u)
        return num / (s * (u * k1(u) + CD * s * num))
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    pos = t > 0
    out[pos] = stehfest(F, a * t[pos], N=12) / b
    return out


def analogue(dt, name):
    tc, ex = TESTS[name], EXTRA[name]
    p = header_params(tc['file'])
    D = lambda t: unit_drawdown(t, tc['kh'], tc['S'], ex['C'], tc['mu'], tc['B'], **p,
                                omega=ex.get('omega'), lam=ex.get('lam'))
    starts = np.cumsum([0.0] + [d for d, _ in tc['rates']])
    T = starts[-1]
    q = [0.0] + [r for _, r in tc['rates']] + [0.0]

    def drop(t):
        return sum((q[i + 1] - q[i]) * D(t - starts[i]) for i in range(len(starts)))
    return drop(np.full(1, T))[0] - drop(T + dt)        # pressure rise after shut-in


def pipeline_setup(dt, rates):
    """Grid and calibrated detector exactly as field_tests.run()."""
    F = superposition(dt, rates)
    k = 2 * len(F) // 3
    dens = (len(F) - k) / (F[-1] - F[k])
    n = int(np.ceil((F[-1] - F[0]) * dens))
    grid = np.linspace(F[0], F[-1], n)
    return F, grid, n


def job(args):
    name, sampling = args
    tc = TESTS[name]
    d = np.loadtxt(FD / tc['file'], delimiter=',', skiprows=1)
    dt_tab, dp_tab = d[:, 0], d[:, 1]
    dt = dt_tab if sampling == 'table' else np.exp(np.linspace(np.log(dt_tab[0]), np.log(dt_tab[-1]), 400))
    sig_true = noise_mad(dp_tab[len(dp_tab) // 2:])
    decimals = 2                                       # printed resolution of the table
    clean = analogue(dt, name)
    F, grid, n = pipeline_setup(dt, tc['rates'])
    scale = (45, 30) if n >= 200 else (30, 15)
    out = dict(name=name, sampling=sampling, n_points=len(dt), n_grid=n, scale=list(scale),
               noise_psi=float(sig_true))
    if sampling == 'table':
        out['analogue_rms_vs_data_psi'] = float(np.sqrt(np.mean((clean - dp_tab) ** 2)))
        out['data_range_psi'] = float(dp_tab.max() - dp_tab.min())
    if DRY:
        return out

    def null_fn(rng, F=F, grid=grid):
        y = (F - F[0]) / (F[-1] - F[0]) * 3.0 + rng.standard_normal(len(F)) * 1e-3
        return np.interp(grid, F, y)
    t0 = time.time()
    det = SSADetector2(n, scales=[scale], two_sided=True, n_mc=300, null_fn=null_fn)
    out['calib_s'] = round(time.time() - t0)
    rng = np.random.default_rng(12345)
    res = {0.2: [], 0.75: []}
    for _ in range(NREC):
        y = np.round(clean + rng.standard_normal(len(dt)) * sig_true, decimals)
        x = np.interp(grid, F, y)
        sig = noise_mad(y[len(y) // 2:])
        cps = det.detect(x)
        for md in res:
            segs = identify2(grid, x, cps, min_len=12, min_decades=md, sigma=sig)
            khs = [70.6 * tc['rates'][-1][1] * tc['B'] * tc['mu'] / s['slope'] for s in segs if s['regime'] == 'radial']
            err = [kh / tc['kh'] - 1 for kh in khs]
            res[md].append(dict(n_cps=len(cps), kh=[round(v) for v in khs],
                                correct=any(abs(e) <= KH_TOL for e in err),
                                spurious=any(abs(e) > KH_TOL for e in err), none=not khs))
    for md, recs in res.items():
        out[f'min_dec_{md}'] = dict(
            correct=float(np.mean([r['correct'] for r in recs])),
            spurious=float(np.mean([r['spurious'] for r in recs])),
            none=float(np.mean([r['none'] for r in recs])),
            mean_cps=float(np.mean([r['n_cps'] for r in recs])),
            records=recs)
    return out


DRY = '--dry' in sys.argv

if __name__ == '__main__':
    jobs = [(name, s) for name in TESTS for s in ('table', 'dense')]
    with Pool(1 if DRY else WORKERS) as pool:
        results = pool.map(job, jobs)
    for r in results:
        line = f"{r['name']:24s} {r['sampling']:5s} pts {r['n_points']:3d} grid {r['n_grid']:4d} scale {r['scale']} noise {r['noise_psi']:.3f}"
        if 'analogue_rms_vs_data_psi' in r:
            line += f"  analogue-data rms {r['analogue_rms_vs_data_psi']:.2f} psi of range {r['data_range_psi']:.0f}"
        print(line)
        for md in (0.2, 0.75):
            m = r.get(f'min_dec_{md}')
            if m:
                print(f"    min {md:4} dec: correct {m['correct']:.2f}  spurious {m['spurious']:.2f}  no radial {m['none']:.2f}  changes/record {m['mean_cps']:.1f}")
    if not DRY:
        json.dump(results, open(RESULTS / 'sparse_analog.json', 'w'), indent=1)
