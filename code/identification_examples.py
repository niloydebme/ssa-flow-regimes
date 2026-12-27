"""
Examples of detection and identification (Fig. 10): the first white-noise record at eps = 0.02 of
ext_study.py for six cases, with the detections and the identification seeded by them.
Writes data/results/identification_examples.json.
"""
import json
import numpy as np
from paths import RESULTS as OUT
import ext_study as E
from detect import SSADetector2, identify2
from ext_methods import gauge_noise, KINDS
eps = 0.02
det = SSADetector2(E.N, scales=[(45, 30)], two_sided=True, n_mc=200, null_fn=E.null_fn_for('dd'))
out = {}
for name in ['homog_k50_S2', 'fault_k50_S2', 'channel', 'comp_k50_10_S2', 'frac_fin', 'dualpor']:
    c = E.case(name)
    rng = np.random.default_rng([2028, E.CASE_NAMES.index(name), KINDS.index('white'), E.NOISE.index(eps)])
    x = c['grid'](gauge_noise('white', c['x'], eps * c['m'], c['t'], rng))
    d = det.detect(x)
    segs = identify2(c['tau'], x, d)
    ok_rad, ok_all, spur = E.judge(name, segs, c['tau'], c['m'])
    out[name] = dict(t=np.exp(c['tau']).tolist(), x=x.tolist(), clean=c['grid'](c['x']).tolist(), m=float(c['m']),
                     det=[int(v) for v in d], correct=ok_all,
                     segs=[dict(start=int(s['start']), end=int(s['end']), regime=s['regime'], n=None if s['n'] is None else float(s['n'])) for s in segs])
    print(name, 'correct' if ok_all else 'NOT correct', [(s['regime'], None if s['n'] is None else round(s['n'], 3)) for s in segs], flush=True)
json.dump(out, open(OUT / "identification_examples.json", "w"))
