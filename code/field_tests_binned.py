"""
Detection and identification on the stimulated-well buildup (Test 1) and the falloff (Test 15) of
Horne (1995) at the settings of the simulated study (Sec. 4).

Each record is put in superposition time F (ln dt for a constant-rate test) and
averaged in bins of equal width in F, PER_DEC bins per decade. The record starts
at the first bin after which no bin is empty, so no value is interpolated. The
detector is calibrated on nulls binned the same way: a straight line in F plus
white noise at the data times. The noise of one sample is estimated from the
late half of the original record, and that of a bin mean as sigma/sqrt(count).
Regimes must span 0.75 decade, n_mc = 200 and (N, M) = (45, 30) for at least 200
points, else (30, 15), all as in the simulated study (Sec. 2.2). For a single rate F is
ln t_e - ln t_p, so the bins are the same as in ln t_e. The buildup of Bourdet et al. (1983) is listed
for its published model; it is too sparse for bins and is analysed in field_tests.py.

Writes data/results/field_tests_binned.json.
"""
import json
import numpy as np
from analytic import dp_drawdown
from detect import SSADetector2, identify2, noise_mad
from field_tests import superposition
from paths import RESULTS, FIELD as FD

PER_DEC = 60          # bins per decade
MIN_DEC = 0.75        # default of the simulated study
N_MC = 200          # as in the simulated study (Sec. 2.2)
SEED = 2031

# rates: (duration hr, rate) up to shut-in for a buildup or falloff; None for a constant-rate test
TESTS = {
    'Bourdet 1983, Example 2': dict(file='bourdet1983_example2_buildup.csv', rates=[(18.04, 1500.0)], q=1500.0, B=1.3, mu=0.5,
                                    kh=1630.0, model='storage and skin, homogeneous (acidised)',
                                    res=dict(h=73.0, phi=0.20, ct=1e-5, rw=0.401, C=7.3e-2, S=-3.5)),
    'Horne 1995, Test 1': dict(file='horne1995/test1_stimulated_well_buildup.csv', rates=None, q=500.0, B=1.315, mu=0.5482,
                              kh=17.95 * 100, model='storage and skin, homogeneous (buildup after long production, analysed as a drawdown)',
                              res=dict(h=100.0, phi=0.20, ct=15.94e-6, rw=0.30, C=2.527, S=-4.318)),   # Horne (1995) Fig. 10.2
    'Horne 1995, Test 15': dict(file='horne1995/test15_falloff.csv', rates=[(720.03, 2300.0)], q=2300.0, B=1.03, mu=4.0,
                               kh=85.38 * 197, model='storage and skin, homogeneous (falloff)',
                               res=dict(h=197.0, phi=0.25, ct=14.95e-6, rw=0.58, C=2.18, S=-3.703)),    # Horne (1995) Fig. 10.39
}


def model_dp(tc, dt):
    """Pressure change of the published interpretation (storage and skin, homogeneous), with the
    effective wellbore radius rw exp(-S) for the negative skins, superposed over the rate history."""
    r = tc['res']; k = tc['kh'] / r['h']; rwe = r['rw'] * np.exp(-r['S'])
    unit = lambda t: dp_drawdown(np.asarray(t, float), k, 0.0, r['phi'], tc['mu'], r['ct'], rwe, r['h'], 1.0, tc['B'], r['C'])
    if tc['rates'] is None:
        return tc['q'] * unit(dt)
    ts = np.cumsum([0.0] + [d for d, _ in tc['rates']]); q = [0.0] + [v for _, v in tc['rates']]
    T = ts[-1]
    p_shut = sum((q[i] - q[i - 1]) * unit(T - ts[i - 1]) for i in range(1, len(q)))
    p = sum((q[i] - q[i - 1]) * unit(T + dt - ts[i - 1]) for i in range(1, len(q))) - q[-1] * unit(dt)
    return p_shut - p                                   # buildup or falloff change since shut-in


def F_of(dt, rates):
    return np.log(dt) if rates is None else superposition(dt, rates)


def binned(F, y, edges):
    idx = np.digitize(F, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    cnt = np.bincount(idx[ok], minlength=len(edges) - 1)
    sm = np.bincount(idx[ok], weights=y[ok], minlength=len(edges) - 1)
    return sm / np.maximum(cnt, 1), cnt


def prepare(tc):
    d = np.loadtxt(FD / tc['file'], delimiter=',', skiprows=1)
    dt, dp = d[:, 0], d[:, 1]
    keep = dt > 0; dt, dp = dt[keep], dp[keep]
    F = F_of(dt, tc['rates'])
    w = np.log(10) / PER_DEC
    edges_all = np.arange(F.min(), F.max() + w, w)
    _, cnt = binned(F, dp, edges_all)
    empty = np.flatnonzero(cnt == 0)
    edges = edges_all[(empty[-1] + 1 if len(empty) else 0):]
    x, cnt = binned(F, dp, edges)
    tau = 0.5 * (edges[:-1] + edges[1:])
    return dt, dp, F, edges, tau, x, cnt


def run():
    rng_seed = np.random.SeedSequence(SEED)
    out = {}
    for (name, tc), ss in zip(TESTS.items(), rng_seed.spawn(len(TESTS))):
        dt, dp, F, edges, tau, x, cnt = prepare(tc)
        sig0 = noise_mad(dp[len(dp) // 2:])
        sig = float(np.median(sig0 / np.sqrt(cnt)))
        n = len(x)
        m_pub = 70.6 * tc['q'] * tc['B'] * tc['mu'] / tc['kh']
        dtg = np.interp(tau, F, dt)
        res = dict(published=dict(kh=tc['kh'], model=tc['model'], m_prime=round(m_pub, 3)), n_points=len(dt),
                   n_bins=n, dt_first_bin=float(dtg[0]), dt_last_bin=float(dtg[-1]), noise_sample=float(sig0),
                   noise_bin=sig, eps=sig / m_pub)
        print(f"\n{name}: {len(dt)} samples -> {n} bins, dt {dtg[0]:.3g}-{dtg[-1]:.3g} h, noise {sig0:.3g} psi "
              f"(bin {sig:.3g}), m' {m_pub:.2f} psi, eps {sig / m_pub:.4f}")
        if n < 45 + 30:                     # one detector window and its test window
            res['note'] = 'too few bins for the detector'
            print('  too few bins for the detector'); out[name] = res; continue
        Fk = F[(F >= edges[0]) & (F < edges[-1])]

        def null_fn(rng):
            y = (Fk - Fk[0]) / (Fk[-1] - Fk[0]) * 3.0 + rng.standard_normal(len(Fk)) * 1e-3
            v, c = binned(Fk, y, edges); return v
        sc = (45, 30) if n >= 200 else (30, 15)
        det = SSADetector2(n, scales=[sc], two_sided=True, n_mc=N_MC, null_fn=null_fn, seed=int(ss.generate_state(1)[0]))
        cps = det.detect(x)
        segs = identify2(tau, x, cps, min_decades=MIN_DEC, sigma=sig)
        rows = []
        for s in segs:
            r = dict(dt_start=float(dtg[s['start']]), dt_end=float(dtg[s['end'] - 1]), start=int(s['start']), end=int(s['end']),
                     n=round(float(s['n']), 3), regime=s['regime'], coef=[float(c) for c in s.get('coef', [])])
            if s['regime'] == 'radial':
                r['kh'] = round(70.6 * tc['q'] * tc['B'] * tc['mu'] / s['slope'], 0)
            rows.append(r)
            extra = f"  kh {r['kh']:.0f} ({(r['kh'] / tc['kh'] - 1) * 100:+.1f}%)" if 'kh' in r else ''
            print(f"  {r['dt_start']:9.4f}-{r['dt_end']:8.3f} h  n {r['n']:+.2f}  {r['regime']}{extra}")
        res.update(change_points_dt=[round(float(dtg[c]), 4) for c in cps], segments=rows, threshold=float(det.cal[0]['thr']))
        print("  detections at dt (h):", res['change_points_dt'])
        out[name] = res
    json.dump(out, open(RESULTS / "field_tests_binned.json", "w"), indent=1)


if __name__ == "__main__":
    run()
