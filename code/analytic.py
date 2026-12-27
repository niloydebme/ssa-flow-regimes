"""
Finite-wellbore solution with storage and skin (Agarwal et al., 1970) in Laplace space,
inverted with the Stehfest algorithm. Field units:

    t_D = 0.0002637 k t / (phi mu c_t r_w^2)    (t in hr)
    p_D = k h dp / (141.2 q B mu)
    C_D = 0.8936 C / (phi c_t h r_w^2)
"""
import numpy as np
from math import factorial
from scipy.special import k0, k1


def stehfest_weights(N=12):
    """Stehfest weights for N terms."""
    V = np.zeros(N)
    for i in range(1, N + 1):
        s = 0.0
        for k in range((i + 1) // 2, min(i, N // 2) + 1):
            s += (k ** (N // 2) * factorial(2 * k)) / (
                factorial(N // 2 - k) * factorial(k) * factorial(k - 1)
                * factorial(i - k) * factorial(2 * k - i))
        V[i - 1] = (-1) ** (N // 2 + i) * s
    return V


def stehfest(F, t, N=12):
    """Inverse Laplace transform of F at the times t."""
    V = stehfest_weights(N)
    t = np.atleast_1d(t).astype(float)
    out = np.zeros_like(t)
    ln2 = np.log(2.0)
    for j, tj in enumerate(t):
        s = np.arange(1, N + 1) * ln2 / tj
        out[j] = ln2 / tj * np.sum(V * F(s))
    return out


def pwD_laplace(s, CD, S):
    """Laplace-space well pressure of the infinite-acting reservoir with storage and skin."""
    rs = np.sqrt(s)
    K0, K1 = k0(rs), k1(rs)
    num = K0 + S * rs * K1
    return num / (s * (rs * K1 + CD * s * num))


def pwD(tD, CD, S, N=12):
    """Dimensionless well pressure at the dimensionless times tD."""
    return stehfest(lambda s: pwD_laplace(s, CD, S), tD, N)


def dimensionless(k, phi, mu, ct, rw, h, q, B, C):
    """Return (tD per hr, pD per psi, C_D)."""
    tD_per_hr = 0.0002637 * k / (phi * mu * ct * rw ** 2)
    pD_per_psi = k * h / (141.2 * q * B * mu)
    CD = 0.8936 * C / (phi * ct * h * rw ** 2)
    return tD_per_hr, pD_per_psi, CD


def dp_drawdown(t_hr, k, S, phi, mu, ct, rw, h, q, B, C):
    """Drawdown dp (psi) for a constant-rate test, infinite acting."""
    a, b, CD = dimensionless(k, phi, mu, ct, rw, h, q, B, C)
    return pwD(a * np.asarray(t_hr), CD, S) / b
