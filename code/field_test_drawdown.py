"""
Finite-conductivity fracture drawdown of Horne (1995, Sec. 8.4.1), data/field/horne1995/fracture_drawdown.csv,
at the settings of the buildup in field_tests.py:
130 points uniform in ln dt, (N, M) = (30, 15), 200 nulls, regimes of at least 0.75 decade, noise
from the late half of the record. The published interpretation, a finite-conductivity fracture with
k = 12.16 md, x_f = 100.9 ft and F_cD = 9.093 (Fig. 8.37), is rebuilt with the semi-analytic model of analytic_check.py.

Writes data/results/field_tests_drawdown.json.
"""
import json
import numpy as np
from detect import SSADetector2, identify2, noise_mad
from analytic_check import fracture_pr, invert

from paths import RESULTS, FIELD
FILE = FIELD / "horne1995" / "fracture_drawdown.csv"
Q, B, MU, H, K, XF, FCD, PHI, CT = 2000.0, 1.5, 0.3, 50.0, 12.16, 100.9, 9.093, 0.24, 14.8e-6   # Horne (1995) Fig. 8.37
N_GRID, SEED = 130, 1


def model_dp(t):
    pr = fracture_pr(FCD)
    tD = 0.0002637 * K * np.asarray(t, float) / (PHI * MU * CT * XF ** 2)
    return invert(pr, tD) / (K * H / (141.2 * Q * B * MU))


def run():
    d = np.loadtxt(FILE, delimiter=',', skiprows=1); dt, dp = d[:, 0], d[:, 1]; F = np.log(dt)
    kh = K * H; m = 70.6 * Q * B * MU / kh
    sig = noise_mad(dp[len(dp) // 2:])
    grid = np.linspace(F[0], F[-1], N_GRID); x = np.interp(grid, F, dp); dtg = np.exp(grid)

    def null_fn(rng):
        y = (F - F[0]) / (F[-1] - F[0]) * 3.0 + rng.standard_normal(len(F)) * 1e-3
        return np.interp(grid, F, y)
    det = SSADetector2(N_GRID, scales=[(30, 15)], two_sided=True, n_mc=200, null_fn=null_fn, seed=SEED)
    cps = det.detect(x)
    rows = []
    for s in identify2(grid, x, cps, min_len=12, min_decades=0.75, sigma=sig):
        r = dict(dt_start=float(dtg[s['start']]), dt_end=float(dtg[s['end'] - 1]), n=round(float(s['n']), 3), regime=s['regime'])
        if s['regime'] == 'radial':
            r['slope_psi'] = float(s['slope']); r['kh'] = round(70.6 * Q * B * MU / s['slope'], 0)
        rows.append(r)
    pm = model_dp(dt)
    tm = np.logspace(-2, 2, 200); dm = np.gradient(model_dp(tm), np.log(tm)) / m
    out = dict(published=dict(kh=kh, model='finite-conductivity fracture, k 12.16 md, xf 100.9 ft, FcD 9.093', m_prime=round(m, 3)),
               n_points=len(dt), n_grid=N_GRID, noise_psi=float(sig), eps=float(sig / m),
               model_rms_pct_range=float(np.sqrt(np.mean((pm - dp) ** 2)) / np.ptp(dp) * 100),
               change_points_dt=[round(float(dtg[c]), 4) for c in cps], segments=rows, threshold=float(det.cal[0]['thr']),
               model_curve=dict(t=tm.tolist(), dpd_over_m=dm.tolist()))
    json.dump(out, open(RESULTS / "field_tests_drawdown.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k != 'model_curve'})


if __name__ == "__main__":
    run()
