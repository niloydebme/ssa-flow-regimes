"""
Despiking and prewhitening before the detector (the filtered detector, Secs. 2.3 and 3.4).

Pipeline: despike, prewhiten, SSA detector calibrated on null records treated the same way, confirmation
by the regime models, identification on the despiked record with the noise level of the prewhitening
estimate. Same records as ext_study (same seeds, 40 per cell), all five noise types, so that the cost of
the filter on records without spikes is seen too.
Writes data/results/despike_study.json; finished cells and the calibration (cal.pkl) are kept in
data/results/despike_study/.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, pickle, time
import numpy as np
from paths import RESULTS
from detect import SSADetector2, identify2, score
from ext_methods import gauge_noise, confirm, prewhiten, despike, KINDS
import ext_study as E

WORKERS = 12
NREC = 40
OUTD = RESULTS / "despike_study"
CAL = None


def _init():
    global CAL
    CAL = pickle.load(open(OUTD / "cal.pkl", "rb"))


def hd_null_fn_for(samp):
    f = E.null_fn_for(samp)
    return lambda rng: prewhiten(despike(f(rng)))[0]


def _cal_job(samp):
    return samp, SSADetector2(E.N - 1, scales=[(45, 30)], two_sided=True, n_mc=200, null_fn=hd_null_fn_for(samp))


def cell_job(args):
    name, kind, eps = args
    f = OUTD / f"{name}__{kind}__{eps}.json"
    if f.exists():
        return f.stem, json.load(open(f))
    c = E.case(name); tau = c['tau']
    det = CAL[c['samp']]
    rng = np.random.default_rng([2028, E.CASE_NAMES.index(name), KINDS.index(kind), E.NOISE.index(eps)])
    M = ('hd', 'hd_conf', 'none_hd')
    acc = {k: dict(hits=0, misses=0, fa=0, correct=0, spurious=0) for k in M}
    nfix = 0
    for _ in range(NREC):
        x = c['grid'](gauge_noise(kind, c['x'], eps * c['m'], c['t'], rng))
        xd = despike(x)
        nfix += int((xd != x).sum())
        y, rho, sg = prewhiten(xd)
        d = [i + 1 for i in det.detect(y)]
        seeds = {'hd': d, 'hd_conf': confirm(tau, xd, d, sigma=sg), 'none_hd': []}
        for k, dd in seeds.items():
            h, mi, fa = score(dd, tau, c['iv'])
            a, b, sp = E.judge(name, identify2(tau, xd, dd, sigma=sg), tau, c['m'])
            for q, v in (('hits', h), ('misses', mi), ('fa', fa), ('correct', b), ('spurious', sp)):
                acc[k][q] += v
    res = {}
    for k, dct in acc.items():
        tot = dct['hits'] + dct['misses']
        res[k] = dict(hit_rate=dct['hits'] / tot if tot else None, fa=dct['fa'] / NREC, correct=dct['correct'] / NREC,
                      spurious=dct['spurious'] / NREC)
    res['_replaced'] = nfix / NREC
    json.dump(res, open(f, "w"), indent=1)
    return f.stem, res


if __name__ == "__main__":
    from multiprocessing import Pool
    from progress import Progress
    OUTD.mkdir(parents=True, exist_ok=True)
    cells = [(n, k, e) for n in E.CASE_NAMES for k in KINDS for e in E.NOISE]
    bar = Progress('despiking study', 1 + len(cells))
    t0 = time.time()
    calf = OUTD / "cal.pkl"
    cal = pickle.load(open(calf, "rb")) if calf.exists() else {}
    todo = [s for s in ('dd', 'bu_homog', 'bu_fault') if s not in cal]
    if todo:
        with Pool(min(WORKERS, len(todo))) as p:
            for samp, d in p.imap_unordered(_cal_job, todo):
                cal[samp] = d
                pickle.dump(cal, open(calf, "wb"))
                print(f"calibrated {samp}  thr {d.cal[0]['thr']:.3f}  [{time.time() - t0:.0f} s]", flush=True)
    bar.step(note='calibrated')
    out = {}
    with Pool(WORKERS, initializer=_init) as p:
        for key, r in p.imap_unordered(cell_job, cells):
            out[key] = r; bar.step(note=key)
            print(f"{key:34s} " + "  ".join(f"{k} {r[k]['hit_rate'] if r[k]['hit_rate'] is None else round(r[k]['hit_rate'], 2)}"
                                             f"/{r[k]['fa']:.2f}/{r[k]['correct']:.2f}" for k in r if k[0] != '_')
                  + f"  replaced {r['_replaced']:.1f}  [{time.time() - t0:.0f} s]", flush=True)
    json.dump(out, open(RESULTS / "despike_study.json", "w"), indent=1)
    print("done", flush=True)
