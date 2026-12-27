"""
Sensitivity to the fixed settings, one setting changed at a time (Sec. 3.6, Table 4).

Records: the 11 cases of the extended study, white noise at eps = 0.02 and 0.05, 20 records each
(seed 2030). Detection settings: segment lengths (N, M), merge gap. Identification
settings: fit factor, fit floor, exponent tolerance, shortest regime, all on the detections of the
base detector. Scoring: hit window. Measures: hit rate, false alarms per record, records interpreted
correctly (SSA-seeded and unseeded identification).
Writes data/results/sens_study.json; the calibrations of the other (N, M) are kept in
data/results/sens_study/cal.pkl.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, pickle, time
import numpy as np
from paths import RESULTS
from detect import SSADetector2, identify2, score
import ext_study as E

WORKERS = 6
NREC = 20
EPS = (0.02, 0.05)
OUTD = RESULTS / "sens_study"
BASE_ID = dict(fit_factor=1.5, fit_floor=2e-3, tol=0.15, min_decades=0.75)
VAR_ID = dict(fit_factor=(1.0, 2.0, 3.0), fit_floor=(1e-3, 5e-3), tol=(0.10, 0.20, 0.30), min_decades=(0.5, 1.0))
SCALES = ((45, 30), (30, 15), (45, 45), (60, 30), (60, 45))   # M >= N/2, the largest admissible L
GAPS = (3, 5, 10)
HIT = (0.15, 0.25, 0.4)
CAL = None


def _cal_job(args):
    (N, M), samp = args
    return ((N, M), samp), SSADetector2(E.N, scales=[(N, M)], two_sided=True, n_mc=200, null_fn=E.null_fn_for(samp))


def _init():
    global CAL
    CAL = pickle.load(open(OUTD / "cal.pkl", "rb"))


def job(args):
    name, eps = args
    f = OUTD / f"{name}__{eps}.json"
    if f.exists():
        return f.stem, json.load(open(f))
    c = E.case(name); tau = c['tau']
    rng = np.random.default_rng([2030, E.CASE_NAMES.index(name), E.NOISE.index(eps)])
    out = {}

    def add(key, h, mi, fa, ok=None):
        d = out.setdefault(key, dict(hits=0, misses=0, fa=0, correct=0))
        d['hits'] += h; d['misses'] += mi; d['fa'] += fa
        if ok is not None:
            d['correct'] += ok

    for _ in range(NREC):
        x = c['grid'](c['x'] + eps * c['m'] * rng.standard_normal(E.N))
        base = None
        for sc in SCALES:
            for gap in (GAPS if sc == SCALES[0] else (5,)):
                d = CAL[(sc, c['samp'])].detect(x, gap=gap)
                ok = E.judge(name, identify2(tau, x, d), tau, c['m'])[1]
                add(f"scale={sc[0]},{sc[1]} gap={gap}", *score(d, tau, c['iv']), ok)
                if sc == SCALES[0] and gap == 5:
                    base = d
        for tol_dec in HIT:
            add(f"hit window={tol_dec}", *score(base, tau, c['iv'], tol_dec=tol_dec))
        for k, vals in VAR_ID.items():
            for v in (BASE_ID[k],) + vals:
                kw = dict(BASE_ID, **{k: v})
                for seed_name, d in (('ssa', base), ('none', [])):
                    ok = E.judge(name, identify2(tau, x, d, **kw), tau, c['m'])[1]
                    add(f"{k}={v} seeds={seed_name}", 0, 0, 0, ok)
    res = {}
    for k, d in out.items():
        tot = d['hits'] + d['misses']
        res[k] = dict(hit_rate=d['hits'] / tot if tot else None, fa=d['fa'] / NREC, correct=d['correct'] / NREC)
    json.dump(res, open(f, "w"), indent=1)
    return f.stem, res


if __name__ == "__main__":
    from multiprocessing import Pool
    from progress import Progress
    OUTD.mkdir(parents=True, exist_ok=True)
    jobs = [(n, e) for n in E.CASE_NAMES for e in EPS]
    bar = Progress('sensitivity study', 1 + len(jobs))
    t0 = time.time()
    calf = OUTD / "cal.pkl"
    cal = pickle.load(open(calf, "rb")) if calf.exists() else {}
    base = pickle.load(open(E.OUTD / "cal.pkl", "rb"))
    for s in ('dd', 'bu_homog', 'bu_fault'):
        cal.setdefault((SCALES[0], s), base[('ssa', s)])
    todo = [(sc, s) for sc in SCALES for s in ('dd', 'bu_homog') if (sc, s) not in cal]
    with Pool(WORKERS) as p:
        for key, d in p.imap_unordered(_cal_job, todo):
            cal[key] = d
            if key[1] == 'bu_homog':                 # the two build-ups share their sampling
                cal[(key[0], 'bu_fault')] = d
            pickle.dump(cal, open(calf, "wb"))
            print(f"calibrated {key}  [{time.time() - t0:.0f} s]", flush=True)
    bar.step(note='calibrated')
    res = {}
    with Pool(WORKERS, initializer=_init) as p:
        for key, r in p.imap_unordered(job, jobs):
            res[key] = r; bar.step(note=key)
            print(f"{key}  [{time.time() - t0:.0f} s]", flush=True)
    summ = {}
    for eps in EPS:
        keys = res[f"{E.CASE_NAMES[0]}__{eps}"].keys()
        for k in keys:
            rows = [res[f"{n}__{eps}"][k] for n in E.CASE_NAMES]
            hr = [r['hit_rate'] for r in rows if r['hit_rate'] is not None]
            summ[f"{k}|{eps}"] = dict(hit_rate=float(np.mean(hr)) if hr else None, fa=float(np.mean([r['fa'] for r in rows])),
                                      correct=float(np.mean([r['correct'] for r in rows])))
            print(f"{eps}  {k:36s} " + "  ".join(f"{q} {v if v is None else round(v, 3)}" for q, v in summ[f'{k}|{eps}'].items()), flush=True)
    json.dump(dict(cells=res, summary=summ), open(RESULTS / "sens_study.json", "w"), indent=1)
    print("done", flush=True)
