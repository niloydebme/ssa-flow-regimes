"""
Gauge noise correlated in physical time (Sec. 3.4).

The 'ar1' noise of ext_methods has one lag-one correlation (0.8) per sample. The records are uniform in
log time, so noise that is correlated in physical time (an Ornstein-Uhlenbeck process with correlation
time Tc) has a lag-one correlation rho_j = exp(-(t_j - t_{j-1}) / Tc) that falls along the record: close
to 1 early, close to 0 late. It is generated exactly at the record times,
    e_j = rho_j e_{j-1} + sqrt(1 - rho_j^2) w_j,   marginal standard deviation sigma.
Tc is set so that rho = 0.8 at the middle sample of the record (in log time), so the average correlation
is comparable with the 'ar1' kind; Tc x 10 is run as well (more correlated).

Pipeline and records as despike_study.py (despike, prewhiten, detector calibrated on treated nulls,
confirmation, identification on the despiked record with the prewhitening noise level), reusing its
calibration (data/results/despike_study/cal.pkl), 40 records per cell, all 11 cases, eps = 0.02 and 0.05.
Writes data/results/ar1_time_study.json.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, pickle, time
import numpy as np
from paths import RESULTS
from detect import identify2, score
from ext_methods import confirm, prewhiten, despike
import ext_study as E

WORKERS = int(os.environ.get("WORKERS", 12))
NREC = 40
NOISE = (0.02, 0.05)
TC_FACTORS = (1, 10)
RHO_MID = 0.8
CAL = None


def _init():
    global CAL
    CAL = pickle.load(open(RESULTS / "despike_study" / "cal.pkl", "rb"))


def ou_noise(t, sigma, tc, rng):
    dt = np.diff(t)
    rho = np.exp(-dt / tc)
    w = rng.standard_normal(len(t))
    e = np.empty(len(t)); e[0] = w[0]
    for j in range(1, len(t)):
        e[j] = rho[j - 1] * e[j - 1] + np.sqrt(1 - rho[j - 1] ** 2) * w[j]
    return sigma * e, rho


def cell_job(args):
    name, eps, fac = args
    c = E.case(name); tau, t = c['tau'], c['t']
    det = CAL[c['samp']]
    j = len(t) // 2
    tc = fac * (t[j] - t[j - 1]) / -np.log(RHO_MID)
    rng = np.random.default_rng([2029, E.CASE_NAMES.index(name), NOISE.index(eps), fac])
    M = ('hd', 'hd_conf', 'none_hd')
    acc = {k: dict(hits=0, misses=0, fa=0, correct=0, spurious=0) for k in M}
    rho_est = []
    for _ in range(NREC):
        e, rho = ou_noise(t, eps * c['m'], tc, rng)
        x = c['grid'](c['x'] + e)
        xd = despike(x)
        y, r_hat, sg = prewhiten(xd)
        rho_est.append(r_hat)
        d = [i + 1 for i in det.detect(y)]
        seeds = {'hd': d, 'hd_conf': confirm(tau, xd, d, sigma=sg), 'none_hd': []}
        for k, dd in seeds.items():
            h, mi, fa = score(dd, tau, c['iv'])
            a, b, sp = E.judge(name, identify2(tau, xd, dd, sigma=sg), tau, c['m'])
            for q, v in (('hits', h), ('misses', mi), ('fa', fa), ('correct', b), ('spurious', sp)):
                acc[k][q] += v
    res = dict(tc_hr=float(tc), rho_first=float(rho[0]), rho_mid=float(rho[j - 1]), rho_last=float(rho[-1]),
               rho_estimated=float(np.mean(rho_est)), n_transitions=len(c['iv']))
    for k, dct in acc.items():
        tot = dct['hits'] + dct['misses']
        res[k] = dict(hits=dct['hits'], misses=dct['misses'], hit_rate=dct['hits'] / tot if tot else None,
                      fa=dct['fa'] / NREC, correct=dct['correct'] / NREC, spurious=dct['spurious'] / NREC)
    return f"{name}|{eps}|{fac}", res


if __name__ == "__main__":
    from multiprocessing import Pool
    cells = [(n, e, f) for n in E.CASE_NAMES for e in NOISE for f in TC_FACTORS]
    t0 = time.time(); out = {}
    with Pool(WORKERS, initializer=_init) as p:
        for key, r in p.imap_unordered(cell_job, cells):
            out[key] = r
            print(f"{key:28s} rho {r['rho_first']:.3f}/{r['rho_mid']:.2f}/{r['rho_last']:.2f} est {r['rho_estimated']:.2f}  "
                  + "  ".join(f"{k} {r[k]['hit_rate'] if r[k]['hit_rate'] is None else round(r[k]['hit_rate'], 2)}"
                              f"/{r[k]['fa']:.2f}/{r[k]['correct']:.2f}" for k in ('hd', 'hd_conf', 'none_hd'))
                  + f"  [{time.time() - t0:.0f} s]", flush=True)
    json.dump(out, open(RESULTS / "ar1_time_study.json", "w"), indent=1)
    for e in NOISE:
        for f in TC_FACTORS:
            rs = [out[f"{n}|{e}|{f}"] for n in E.CASE_NAMES]
            mean = lambda k, q: np.mean([r[k][q] for r in rs if r[k][q] is not None])
            print(f"eps {e} Tc x{f}: SSA-f conf hit {mean('hd_conf', 'hit_rate'):.2f} fa {mean('hd_conf', 'fa'):.2f} "
                  f"correct {mean('hd_conf', 'correct'):.2f} | none correct {mean('none_hd', 'correct'):.2f}")
    print("done", flush=True)
