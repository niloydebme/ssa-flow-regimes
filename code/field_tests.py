"""
Detection and identification on the acidised-well buildup of Bourdet et al. (1983), Example 2 (Sec. 4).

The buildup is put in superposition time F(dt) = sum_i (q_i - q_{i-1}) / (q_n - q_{n-1}) ln(T - t_{i-1}),
in which radial flow is a straight line of slope m' = 70.6 q B mu / kh, with q the last rate before
shut-in. The record is interpolated to a uniform grid in F at the sample density of its last third,
where the samples are densest. The detector is calibrated on null records with the same sampling, a
straight line in F with white noise at the data times interpolated to the grid. The noise level is
taken from the late half of the original samples.

Writes data/results/field_tests.json.
"""
import json
import numpy as np
from detect import SSADetector2, identify2, noise_mad
from paths import RESULTS, FIELD as FD

MIN_DEC = 0.75

TESTS = {
    'Bourdet 1983, Example 2': dict(file='bourdet1983_example2_buildup.csv', rates=[(18.04, 1500.0)], B=1.3, mu=0.5,
                                    kh=1630.0, S=-3.5, model='storage and skin, homogeneous (acidised)'),
}


def superposition(dt, rates):
    """F(dt) for a buildup after the (duration, rate) history."""
    t_starts = np.cumsum([0.0] + [d for d, _ in rates])
    q = [0.0] + [r for _, r in rates] + [0.0]
    T = t_starts[-1] + dt
    dq_last = q[-1] - q[-2]
    F = np.zeros_like(dt)
    for i in range(1, len(q)):
        F += (q[i] - q[i - 1]) / dq_last * np.log(T - t_starts[i - 1])
    return F


def run():
    out = {}
    for name, tc in TESTS.items():
        d = np.loadtxt(FD / tc['file'], delimiter=',', skiprows=1)
        dt, dp = d[:, 0], d[:, 1]
        F = superposition(dt, tc['rates'])
        k = 2 * len(F) // 3
        dens = (len(F) - k) / (F[-1] - F[k])
        n = int(np.ceil((F[-1] - F[0]) * dens))
        grid = np.linspace(F[0], F[-1], n)
        sig = noise_mad(dp[len(dp) // 2:])
        x = np.interp(grid, F, dp)
        m_pub = 70.6 * tc['rates'][-1][1] * tc['B'] * tc['mu'] / tc['kh']

        def null_fn(rng, F=F, grid=grid):
            y = (F - F[0]) / (F[-1] - F[0]) * 3.0 + rng.standard_normal(len(F)) * 1e-3
            return np.interp(grid, F, y)

        scale = (45, 30) if n >= 200 else (30, 15)
        det = SSADetector2(n, scales=[scale], two_sided=True, n_mc=200, null_fn=null_fn)
        cps = det.detect(x)
        segs = identify2(grid, x, cps, min_len=12, min_decades=MIN_DEC, sigma=sig)
        dt_grid = np.interp(grid, F, dt)
        rows = []
        for s in segs:
            r = dict(dt_start=float(dt_grid[s['start']]), dt_end=float(dt_grid[s['end'] - 1]), n=round(s['n'], 3), regime=s['regime'])
            if s['regime'] == 'radial':
                r['slope_psi'] = round(s['slope'], 2); r['kh'] = round(70.6 * tc['rates'][-1][1] * tc['B'] * tc['mu'] / s['slope'], 0)
            rows.append(r)
        out[name] = dict(published=dict(kh=tc['kh'], S=tc['S'], model=tc['model'], m_prime=round(m_pub, 2)),
                         n_points=len(F), n_grid=n, noise_psi=float(sig),
                         change_points_dt=[round(float(dt_grid[c]), 4) for c in cps], segments=rows,
                         threshold=float(det.cal[0]['thr']))
        print(f"{name}: {len(F)} samples, grid {n}, scale {scale}, noise {sig:.3f} psi, published kh {tc['kh']:.0f} md ft")
        print(f"  detections at dt (h): {out[name]['change_points_dt']}")
        for r in rows:
            extra = f"  kh {r['kh']:.0f} md ft ({(r['kh'] / tc['kh'] - 1) * 100:+.1f}%)" if 'kh' in r else ''
            print(f"  {r['dt_start']:8.4f}-{r['dt_end']:8.3f} h  n = {r['n']:+.2f}  {r['regime']}{extra}", flush=True)
    json.dump(out, open(RESULTS / "field_tests.json", "w"), indent=1)


if __name__ == "__main__":
    run()
