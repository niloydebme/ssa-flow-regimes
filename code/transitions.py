"""
Transition intervals from the noise-free derivative d' = d dp / d ln t.
Transition 1 (storage to radial): from the end of the unit slope
(d ln d'/d ln t < 0.8) to the start of radial flow (d' within 10 % of m').
Transition 2: from the end of radial flow to the start of the late regime
(log-slope > 0.8 for a closed boundary, or d' within 10 % of the new level).
"""
import numpy as np

K_WELL = {'homog_k10_S5': 10, 'homog_k50_S2': 50, 'homog_k200_S0': 200, 'fault_k50_S2': 50, 'comp_k50_10_S2': 50}
LATE = {'homog_k10_S5': 'boundary', 'homog_k50_S2': 'boundary', 'homog_k200_S0': 'boundary',
        'fault_k50_S2': 2.0, 'comp_k50_10_S2': 5.0}


def intervals(name, T, dp, Q=800.0, B=1.15, MU=1.2, H=150.0):
    tau = np.log(T)
    m = 70.6 * Q * B * MU / (K_WELL[name] * H)
    d = np.gradient(dp, tau) / m
    sl = np.gradient(np.log(np.maximum(d, 1e-12)), tau)
    per_dec = int(round(np.log(10) / (tau[1] - tau[0])))
    near1 = np.abs(d - 1) < 0.1
    i0 = next(i for i in range(len(d)) if near1[i:i + per_dec // 2].all())
    i1 = i0
    while i1 + 1 < len(d) and d[i1 + 1] < 1.1:
        i1 += 1
    ia = next((i for i in range(i0) if sl[i] < 0.8), 0)
    if LATE[name] == 'boundary':
        j = next((i for i in range(i1, len(d)) if sl[i] > 0.8), len(d) - 1)
    else:
        j = next((i for i in range(i1, len(d)) if abs(d[i] / LATE[name] - 1) < 0.1), len(d) - 1)
    return [(T[ia], T[i0]), (T[i1], T[j])], m
