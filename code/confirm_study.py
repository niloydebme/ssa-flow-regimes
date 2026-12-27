"""
Confirmation of the detections by the regime models (ext_methods.confirm, Secs. 2.3 and 3.3).

(a) Whole records of one curved regime (linear, bilinear, pseudo-steady) and the calibration
    null: false-alarm rate per record with and without confirmation, 40 records per noise level.
(b) The records of the extended study (same seeds, 40 per cell): hit rate, false alarms and seeded
    identification for SSA and prewhitened SSA with and without confirmation, and unseeded identification
    with the noise level of the prewhitening estimate (none_pw). The plain SSA numbers repeat ext_study.
Writes data/results/confirm_study.json; finished cells are kept in data/results/confirm_study/.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, pickle, time
import numpy as np
from paths import RESULTS
from detect import identify2, score
from ext_methods import gauge_noise, confirm, prewhiten, KINDS
import ext_study as E

WORKERS = 12
NREC = 40
OUTD = RESULTS / "confirm_study"
REL = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
CAL = None


def _init():
    global CAL
    CAL = pickle.load(open(E.OUTD / "cal.pkl", "rb"))


def curved_job(args):
    name, rel = args
    T = E.BASE['t_hr']; tau = np.log(T); tt = tau - tau[-1]
    x0 = {'linear': 1 + np.exp(0.5 * tt), 'bilinear': 1 + np.exp(0.25 * tt), 'pseudo-steady': 1 + np.exp(tt),
          'semilog line': 1 + 3 * (tau - tau[0]) / (tau[-1] - tau[0])}[name]
    rng = np.random.default_rng([17, int(-np.log10(rel) * 10)])
    sig = rel * (x0.max() - x0.min())
    det = CAL[('ssa', 'dd')]
    raw = conf = 0
    for _ in range(40):
        x = x0 + sig * rng.standard_normal(len(x0))
        d = det.detect(x)
        raw += len(d) > 0
        conf += len(confirm(tau, x, d)) > 0
    return f"{name}|{rel}", dict(raw=raw / 40, confirmed=conf / 40)


def cell_job(args):
    """Same records as ext_study.run_cell (same seed and order of draws)."""
    name, kind, eps = args
    f = OUTD / f"{name}__{kind}__{eps}.json"
    if f.exists():
        return f.stem, json.load(open(f))
    c = E.case(name); tau = c['tau']
    det = CAL[('ssa', c['samp'])]; det_pw = CAL[('ssa_pw', c['samp'])]
    rng = np.random.default_rng([2028, E.CASE_NAMES.index(name), KINDS.index(kind), E.NOISE.index(eps)])
    M = ('ssa', 'ssa_conf', 'ssa_pw', 'ssa_pw_conf', 'none_pw')
    acc = {k: dict(hits=0, misses=0, fa=0, correct=0, spurious=0) for k in M}
    for _ in range(NREC):
        x = c['grid'](gauge_noise(kind, c['x'], eps * c['m'], c['t'], rng))
        y, rho, sg = prewhiten(x)
        d = det.detect(x)
        dp = [i + 1 for i in det_pw.detect(y)]
        seeds = {'ssa': (d, None), 'ssa_conf': (confirm(tau, x, d), None), 'ssa_pw': (dp, sg),
                 'ssa_pw_conf': (confirm(tau, x, dp, sigma=sg), sg), 'none_pw': ([], sg)}
        for k, (dd, sig) in seeds.items():
            h, mi, fa = score(dd, tau, c['iv'])
            a, b, sp = E.judge(name, identify2(tau, x, dd, sigma=sig), tau, c['m'])
            for q, v in (('hits', h), ('misses', mi), ('fa', fa), ('correct', b), ('spurious', sp)):
                acc[k][q] += v
    res = {}
    for k, d in acc.items():
        tot = d['hits'] + d['misses']
        res[k] = dict(hit_rate=d['hits'] / tot if tot else None, fa=d['fa'] / NREC, correct=d['correct'] / NREC,
                      spurious=d['spurious'] / NREC)
    json.dump(res, open(f, "w"), indent=1)
    return f.stem, res


if __name__ == "__main__":
    from multiprocessing import Pool
    from progress import Progress
    OUTD.mkdir(parents=True, exist_ok=True)
    names = ('semilog line', 'linear', 'bilinear', 'pseudo-steady')
    cj = [(n, r) for n in names for r in REL]
    cells = [(n, k, e) for n in E.CASE_NAMES for k in KINDS for e in E.NOISE]
    bar = Progress('confirmation study', len(cj) + len(cells))
    t0 = time.time()
    out = {'curved': {}, 'cells': {}}
    cf = OUTD / "curved.json"
    with Pool(WORKERS, initializer=_init) as p:
        if cf.exists():
            out['curved'] = json.load(open(cf)); bar.step(len(cj))
        else:
            for key, r in p.imap_unordered(curved_job, cj):
                out['curved'][key] = r; bar.step(note=key)
                print(f"curved {key:28s} raw {r['raw']:.2f}  confirmed {r['confirmed']:.2f}  [{time.time() - t0:.0f} s]", flush=True)
            json.dump(out['curved'], open(cf, "w"), indent=1)
        for key, r in p.imap_unordered(cell_job, cells):
            out['cells'][key] = r; bar.step(note=key)
            print(f"{key:34s} " + "  ".join(f"{k} {r[k]['hit_rate'] if r[k]['hit_rate'] is None else round(r[k]['hit_rate'], 2)}"
                                             f"/{r[k]['fa']:.2f}/{r[k]['correct']:.2f}" for k in r) + f"  [{time.time() - t0:.0f} s]", flush=True)
    out['rel'] = REL
    json.dump(out, open(RESULTS / "confirm_study.json", "w"), indent=1)
    print("done", flush=True)
