"""
Data of the calibration figures; writes data/results/extra_figdata.json.

trace   per-L standardised log statistic and the forward and backward consensus
        (normalised by the threshold) for an H2 record at sigma/m' = 0.02
null    largest normalised consensus on 300 fresh calibration-null records
curved  false-alarm rate on whole records of one curved regime against the
        noise-to-range ratio (40 records per level)
"""
import json
import numpy as np
from paths import RESULTS
from detect import SSADetector2, ssa_statistic
from progress import Progress
from transitions import intervals

D = np.load(RESULTS / "base_cases.npz"); T = D['t_hr']; TAU = np.log(T); n = len(T)
REL = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
tt = TAU - TAU[-1]
CURVED = {'linear': 1 + np.exp(0.5 * tt), 'bilinear': 1 + np.exp(0.25 * tt), 'pseudo-steady': 1 + np.exp(tt)}
N_NULL, N_REC = 300, 40

bar = Progress('calibration figure data', 2 + N_NULL + 2 * len(REL) * N_REC)
det = SSADetector2(n, scales=[(45, 30)], two_sided=True, n_mc=200)
bar.step(note='calibration')
cfg = det.cal[0]
out = {'threshold': float(cfg['thr']), 'Ls': cfg['Ls'], 'N': cfg['N'], 'M': cfg['M']}



def trace_record():
    """First record of case H2 at sigma/m' = 0.02 (seed 2027, 20 records per case and level); cached."""
    cache = RESULTS / "trace_record.json"
    if cache.exists():
        return np.array(json.load(open(cache))['homog_k50_S2']['x'])
    MP = {c: intervals(c, T, D[c])[1] for c in D.files if c != 't_hr'}
    rng = np.random.default_rng(2027)
    out = {}
    for c in MP:
        for nl in [0.01, 0.02, 0.05, 0.1]:
            for i in range(20):
                x = D[c] + nl * MP[c] * rng.standard_normal(n)
                if nl == 0.02 and i == 0:
                    out[c] = dict(x=x.tolist())
    json.dump(out, open(cache, 'w'))
    return np.array(out['homog_k50_S2']['x'])


# statistic along one H2 record
x = trace_record()
tr = {}
for name, xx in [('forward', x), ('backward', x[::-1])]:
    logs = {L: np.log(ssa_statistic(xx, L, cfg['N'], cfg['M'])) for L in cfg['Ls']}
    z = {L: (logs[L] - cfg['mu'][L]) / cfg['sd'][L] for L in cfg['Ls']}
    cons = det._series(cfg, logs) / cfg['thr']
    if name == 'backward':
        cons = cons[::-1]; z = {L: v[::-1] for L, v in z.items()}
    tr[name] = dict(consensus=np.nan_to_num(cons, nan=-99).tolist(),
                    perL={str(L): np.nan_to_num(v / cfg['thr'], nan=-99).tolist() for L, v in z.items()})
tr['detections'] = [int(v) for v in det.detect(x)]
out['trace'] = tr
bar.step(note='trace')

rng = np.random.default_rng(99)
tau01 = np.linspace(0, 1, n)
out['null_max'] = []
for _ in range(N_NULL):
    out['null_max'].append(float(det.max_statistic(1.0 + 3.0 * tau01 + 1e-3 * rng.standard_normal(n))))
    bar.step(note='fresh nulls')

# curved regimes: each rate is appended to a log, and a regime with all levels logged is not recomputed
log = RESULTS / "extra_curved_log.txt"
done = {}
if log.exists():
    for line in log.read_text().splitlines():
        name, rel, fa = line.split()
        done.setdefault(name, []).append(float(fa))
out['curved'] = {'rel': REL}
for name, x0 in CURVED.items():
    if len(done.get(name, [])) == len(REL):
        out['curved'][name] = done[name]; continue
    fa = []
    for rel in REL:
        rng = np.random.default_rng(17)
        sig = rel * (x0.max() - x0.min())
        k = 0
        for _ in range(N_REC):
            k += det.max_statistic(x0 + sig * rng.standard_normal(n)) > 1.0
            bar.step(note=f'{name} {rel:.0e}')
        fa.append(k / N_REC)
        with open(log, 'a') as fh:
            fh.write(f"{name} {rel} {k / N_REC}\n")
    out['curved'][name] = fa

json.dump(out, open(RESULTS / "extra_figdata.json", 'w'))
print('fresh-null false-alarm rate', np.mean(np.array(out['null_max']) > 1))
