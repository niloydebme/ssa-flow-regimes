"""
Simulated study of Sec. 3: the 11 cases, five types of gauge noise and the baselines.

Cases: the five drawdowns of base_cases.py (H1-C) and the six cases of ext_cases.py (fracture with linear flow, fracture
with bilinear flow, channel, double porosity, two build-ups). Noise: white, AR(1), drift, quantisation
and spikes (ext_methods.gauge_noise) at sigma = eps m', eps = 0.01, 0.02, 0.05, 0.1, 40 records each.

Methods on every record:
  ssa      the plain detector (two-sided, white-noise calibration) and identify2 seeded by it
  ssa_pw   the same after AR(1) prewhitening (calibrated on prewhitened nulls); identify2 on the
           original record with the noise level of the prewhitening estimate
  rpelt    PELT with the regime-model cost, penalty tuned for the best identification on separate
           screening records (stage 0), and identify2 seeded by it
  rpelt_cal the same with the penalty calibrated for a false-alarm rate of 5 % per record on the null
           of the SSA detector (line in tau plus white noise), the matched detection comparison
  rpelt_pw the same on the prewhitened record
  lpelt    PELT with the piecewise-linear cost (BIC penalty)
  bourdet  automated derivative picking (detection only)
  none     identify2 without seeds

Stage 0 tunes the rPELT penalty, stage 1 calibrates the detectors (kept in data/results/ext_study/cal.pkl),
stage 2 runs the records. Every (case, noise, level) is saved to data/results/ext_study/<key>.json and
skipped when the run is restarted. Summary in data/results/ext_study.json.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')     # one BLAS thread per pool worker
import json, pickle, time
import numpy as np
from paths import RESULTS
from detect import SSADetector2, identify2, pelt_detect, bourdet_detect, score
from ext_methods import gauge_noise, prewhiten, regime_pelt, truth_intervals, calibrate_penalty, KINDS
from transitions import intervals as base_intervals

WORKERS = 8
NOISE = (0.01, 0.02, 0.05, 0.1)
NREC = 40
OUTD = RESULTS / "ext_study"
N = 400

BASE = np.load(RESULTS / "base_cases.npz")
EX = np.load(RESULTS / "ext_cases.npz")
BASE_LATE = {'homog_k10_S5': None, 'homog_k50_S2': 'pss', 'homog_k200_S0': 'pss', 'fault_k50_S2': 2.0, 'comp_k50_10_S2': 5.0}
EX_LIB = {'frac_inf': (0.5, 0.0), 'frac_fin': (0.25, 0.0), 'channel': (0.0, 0.5), 'dualpor': (0.0,),
          'bu_homog': (0.0,), 'bu_fault': (0.0,)}
ALLOWED = {'frac_inf': {'linear', 'radial', 'storage or pseudo-steady'},
           'frac_fin': {'bilinear', 'linear', 'radial', 'storage or pseudo-steady'},
           'channel': {'linear', 'radial', 'storage or pseudo-steady'}}
CASE_NAMES = [c for c in BASE.files if c != 't_hr'] + list(EX_LIB)


def case(name):
    """Sample times, clean samples, analysis grid (tau), map samples -> grid, m', truth intervals, sampling key."""
    if name in BASE.files:
        t = BASE['t_hr']; x = BASE[name]; tau = np.log(t)
        mp = base_intervals(name, t, x)[1]
        return dict(t=t, x=x, tau=tau, grid=lambda y: y, m=mp, iv=base_intervals(name, t, x)[0], samp='dd')
    m = float(EX[name + '_m'])
    if name.startswith('bu_'):
        dt, te, x = EX[name + '_dt'], EX[name + '_t'], EX[name]
        tau = np.linspace(np.log(te[0]), np.log(te[-1]), N)
        to_grid = lambda y, a=np.log(te), b=tau: np.interp(b, a, y)
        iv, _ = truth_intervals(tau, to_grid(x), lib=EX_LIB[name])
        return dict(t=dt, x=x, tau=tau, grid=to_grid, m=m, iv=iv, samp=name)
    t = EX[name + '_t']; x = EX[name]; tau = np.log(t)
    iv, _ = truth_intervals(tau, x, lib=EX_LIB[name])
    return dict(t=t, x=x, tau=tau, grid=lambda y: y, m=m, iv=iv, samp='dd')


def null_fn_for(samp):
    """Null records (line in tau plus white noise) with the sampling of the case."""
    if samp == 'dd':
        tau = np.linspace(0, 1, N)
        return lambda rng: 1.0 + 3.0 * tau + rng.standard_normal(N) * 1e-3
    c = case(samp)
    lt = np.log(EX[samp + '_t'])
    return lambda rng: c['grid'](1.0 + 3.0 * (lt - lt[0]) / (lt[-1] - lt[0]) + rng.standard_normal(N) * 1e-3)


def pw_null_fn_for(samp):
    f = null_fn_for(samp)
    return lambda rng: prewhiten(f(rng))[0]


# ── judging the identification ───────────────────────────────────────────
def judge(name, segs, tau, m):
    t = np.exp(tau)
    lab = lambda s: s['regime']
    rad = [s for s in segs if lab(s) == 'radial']
    ok = lambda s, ref, tol: s['slope'] is not None and abs(s['slope'] / ref - 1) < tol
    if name in BASE_LATE:
        first = rad[0] if rad else None
        ok_rad = first is not None and ok(first, m, 0.05)
        after = [s for s in segs if first is not None and s['start'] > first['start']]
        late = BASE_LATE[name]
        if late is None:
            ok_late = first is not None and not any(lab(s) not in ('unresolved', 'transition') for s in after)
        elif late == 'pss':
            ok_late = any(lab(s) == 'storage or pseudo-steady' for s in after)
        else:
            ok_late = first is not None and any(lab(s) == 'radial' and abs(s['slope'] / first['slope'] / late - 1) < 0.10 for s in after)
        allowed = {'radial', 'storage or pseudo-steady'}
    elif name in ('frac_inf', 'frac_fin', 'channel'):
        want = {'frac_inf': 'linear', 'frac_fin': 'bilinear', 'channel': 'linear'}[name]
        good = [s for s in rad if ok(s, m, 0.05)]
        ok_rad = bool(good)
        if name == 'channel':
            ok_late = ok_rad and any(lab(s) == want and s['start'] > good[0]['start'] for s in segs)
        else:
            ok_late = ok_rad and any(lab(s) == want and s['end'] <= good[0]['start'] + 1 for s in segs)
        allowed = ALLOWED[name]
    elif name == 'dualpor':
        late_r = [s for s in rad if t[s['start']] > 100.0]
        early_r = [s for s in rad if t[s['end'] - 1] < 5.0]
        ok_rad = any(ok(s, m, 0.05) for s in late_r)
        ok_late = ok_rad and any(ok(s, m, 0.10) for s in early_r)
        allowed = {'radial', 'storage or pseudo-steady'}
    else:                                   # build-ups
        first = rad[0] if rad else None
        ok_rad = first is not None and ok(first, m, 0.05)
        after = [s for s in segs if first is not None and s['start'] > first['start']]
        if name == 'bu_homog':
            ok_late = ok_rad and not any(lab(s) not in ('unresolved', 'transition') and not
                                         (lab(s) == 'radial' and ok(s, first['slope'], 0.10)) for s in after)
        else:
            ok_late = ok_rad and any(lab(s) == 'radial' and abs(s['slope'] / first['slope'] / 2.0 - 1) < 0.10 for s in after)
        allowed = {'radial', 'storage or pseudo-steady'}
    spur = sum(lab(s) not in allowed | {'transition', 'unresolved'} for s in segs)
    return bool(ok_rad), bool(ok_rad and ok_late), int(spur)


# ── workers ──────────────────────────────────────────────────────────────
CAL = None


def _init():
    global CAL
    CAL = pickle.load(open(OUTD / "cal.pkl", "rb"))


def _cal_job(args):
    kind, samp = args
    f = null_fn_for(samp) if kind == 'ssa' else pw_null_fn_for(samp)
    n = N if kind == 'ssa' else N - 1
    return (kind, samp), SSADetector2(n, scales=[(45, 30)], two_sided=True, n_mc=200, null_fn=f)


def _tune_job(args):
    c_pen, recs = args
    out = []
    for name, x in recs:
        c = case(name)
        segs = identify2(c['tau'], x, regime_pelt(c['tau'], x, c_pen=c_pen))
        out.append(judge(name, segs, c['tau'], c['m'])[1])
    return c_pen, float(np.mean(out))


def run_cell(args):
    name, kind, eps = args
    key = f"{name}|{kind}|{eps}"
    f = OUTD / (key.replace('|', '__') + ".json")
    if f.exists():
        return key, json.load(open(f))
    c = case(name)
    tau, iv = c['tau'], c['iv']
    rng = np.random.default_rng([2028, CASE_NAMES.index(name), KINDS.index(kind), NOISE.index(eps)])
    det = CAL[('ssa', c['samp'])]; det_pw = CAL[('ssa_pw', c['samp'])]; cpen = CAL['rpelt_c']
    M = ('ssa', 'ssa_pw', 'rpelt', 'rpelt_cal', 'rpelt_pw', 'lpelt', 'bourdet', 'none')
    acc = {k: dict(hits=0, misses=0, fa=0, radial=0, correct=0, spurious=0) for k in M}
    rhos = []
    for r in range(NREC):
        x = c['grid'](gauge_noise(kind, c['x'], eps * c['m'], c['t'], rng))
        y, rho, s = prewhiten(x)
        rhos.append(rho)
        seeds = {'ssa': det.detect(x), 'ssa_pw': [i + 1 for i in det_pw.detect(y)],
                 'rpelt': regime_pelt(tau, x, c_pen=cpen),
                 'rpelt_cal': regime_pelt(tau, x, c_pen=CAL[('rpelt_cal', c['samp'])][0]),
                 'rpelt_pw': [i + 1 for i in regime_pelt(tau[1:], y, c_pen=cpen)],
                 'lpelt': pelt_detect(tau, x), 'bourdet': bourdet_detect(tau, x)[0], 'none': []}
        for k, d in seeds.items():
            if k != 'none':
                h, mi, fa = score(d, tau, iv)
                acc[k]['hits'] += h; acc[k]['misses'] += mi; acc[k]['fa'] += fa
            if k == 'bourdet':
                continue
            sig = s if k.endswith('_pw') else None
            segs = identify2(tau, x, d, sigma=sig)
            a, b, sp = judge(name, segs, tau, c['m'])
            acc[k]['radial'] += a; acc[k]['correct'] += b; acc[k]['spurious'] += sp
    res = {k: {q: v / NREC if q != 'hits' and q != 'misses' else v for q, v in d.items()} for k, d in acc.items()}
    for k in res:
        tot = acc[k]['hits'] + acc[k]['misses']
        res[k]['hit_rate'] = acc[k]['hits'] / tot if tot else None
    res['rho_mean'] = float(np.mean(rhos)); res['n_transitions'] = len(iv)
    json.dump(res, open(f, "w"), indent=1)
    return key, res


if __name__ == "__main__":
    from multiprocessing import Pool
    from progress import Progress
    OUTD.mkdir(parents=True, exist_ok=True)
    cells = [(n, k, e) for n in CASE_NAMES for k in KINDS for e in NOISE]
    bar = Progress('simulated study', 2 + len(cells))
    t0 = time.time()
    calf = OUTD / "cal.pkl"
    cal = pickle.load(open(calf, "rb")) if calf.exists() else {}
    if 'rpelt_c' not in cal:
        rng = np.random.default_rng(2026)                    # screening records, not used in stage 2
        recs = []
        for name in [c for c in BASE.files if c != 't_hr']:
            c = case(name)
            for eps in NOISE:
                for _ in range(10):
                    recs.append((name, c['x'] + eps * c['m'] * rng.standard_normal(N)))
        grid = (3, 6, 12, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400)
        with Pool(WORKERS) as p:
            tune = dict(p.map(_tune_job, [(g, recs) for g in grid]))
        cal['rpelt_c'] = max(grid, key=lambda g: (tune[g], g))
        cal['rpelt_tune'] = tune
        pickle.dump(cal, open(calf, "wb"))
        print(f"stage 0: rPELT penalty tuning {tune}, chosen c = {cal['rpelt_c']}  [{time.time() - t0:.0f} s]", flush=True)
    for samp in ('dd', 'bu_homog', 'bu_fault'):
        if ('rpelt_cal', samp) not in cal:
            tau_s = case('homog_k50_S2' if samp == 'dd' else samp)['tau']
            cal[('rpelt_cal', samp)] = calibrate_penalty(lambda x, c: regime_pelt(tau_s, x, c_pen=c), null_fn_for(samp))
            pickle.dump(cal, open(calf, "wb"))
            print(f"stage 0: rPELT penalty for 5 % false alarms, {samp}: {cal[('rpelt_cal', samp)]}  [{time.time() - t0:.0f} s]", flush=True)
    bar.step(note='penalty tuned')
    jobs = [(k, s) for k in ('ssa', 'ssa_pw') for s in ('dd', 'bu_homog', 'bu_fault') if (k, s) not in cal]
    if jobs:
        with Pool(WORKERS) as p:
            for key, d in p.imap_unordered(_cal_job, jobs):
                cal[key] = d
                pickle.dump(cal, open(calf, "wb"))
                print(f"stage 1: calibrated {key}  thr {d.cal[0]['thr']:.3f}  [{time.time() - t0:.0f} s]", flush=True)
    bar.step(note='calibrated')
    with Pool(WORKERS, initializer=_init) as p:
        for key, res in p.imap_unordered(run_cell, cells):
            bar.step(note=key)
            print(f"{key:32s} " + "  ".join(f"{k} {res[k]['hit_rate'] if res[k]['hit_rate'] is None else round(res[k]['hit_rate'], 2)}"
                                             f"/{res[k]['fa']:.2f}/{res[k]['correct']:.2f}" for k in ('ssa', 'ssa_pw', 'rpelt', 'rpelt_cal', 'none'))
                  + f"  rho {res['rho_mean']:.2f}  [{time.time() - t0:.0f} s]", flush=True)
    summary = {}
    for n, k, e in cells:
        summary[f"{n}|{k}|{e}"] = json.load(open(OUTD / f"{n}__{k}__{e}.json"))
    summary['_settings'] = dict(rpelt_c=cal['rpelt_c'], rpelt_tune=cal['rpelt_tune'], nrec=NREC, noise=NOISE,
                                kinds=KINDS, intervals={n: case(n)['iv'] for n in CASE_NAMES})
    json.dump(summary, open(RESULTS / "ext_study.json", "w"), indent=1, default=float)
    print("done", flush=True)
