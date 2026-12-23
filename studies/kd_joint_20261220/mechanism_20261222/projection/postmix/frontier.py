"""Post-mix wrong-class mass for one sorted person/action group. No student outputs."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit


def ceiling(delta, h, rho):
    if np.ndim(h) == 0:
        return h - rho * delta
    # The per-row caps already have slopes <= 1. Only harder rows constrain the roof.
    return np.minimum.accumulate((h + rho * delta)[::-1])[::-1] - rho * delta


def upper(delta, a, h, beta, rho):
    """Most dispersed feasible mass at a given minimum slope and binding top cap."""
    roof = ceiling(delta, h, rho)
    top = roof[-1]

    def at(shift):
        return expit(np.minimum(top + shift - delta, roof))

    surplus = a @ expit(roof) - beta
    assert surplus >= -1e-13
    if surplus < 1e-14:
        return expit(roof)  # The two envelopes meet at M (up to root tolerance).
    offset = brentq(lambda b: a @ at(b) - beta, 0, (1 - rho) * delta[0] + 1e-12, xtol=1e-13)
    return at(offset)


def protect(ell, weight, p, rho):
    """Smallest possible top mass at P2 variance, for a feasible P2-or-better slope."""
    if np.count_nonzero(np.diff(ell)) < 3:
        return p
    a = weight / weight.sum()
    beta, top = a @ p, logit(p[-1])
    delta = ell[-1] - ell
    capacity = lambda h: a @ expit(h - rho * delta) - beta
    if capacity(top) <= 1e-14:
        assert capacity(top) > -1e-13
        return p
    low = brentq(capacity, logit(beta), top, xtol=1e-14)

    def gap(h):
        x = upper(delta, a, h, beta, rho)
        return a @ ((x - p) * (x + p - 2 * beta))

    if gap(top) <= 0:
        assert gap(top) > -1e-13
        return upper(delta, a, top, beta, rho)
    h = brentq(gap, low, top, xtol=1e-13)
    return upper(delta, a, h, beta, rho)


def frontier(ell, weight, p, soft, drop=None):
    """P2 minimum slope, M and the variance-preserving optimum. Inputs sorted by ell."""
    assert np.all(np.diff(ell) >= 0) and weight.min() > 0 and 0 < p[-1] < soft < 1
    delta = ell[-1] - ell
    if not delta[0]:
        return np.nan, np.nan, p, np.nan, p
    a = weight / weight.sum()
    beta, h = a @ p, logit(p[-1])
    # Stable P2 secant at the two hardest distinct levels, including near-ties.
    dz = delta[np.searchsorted(ell, ell[-1]) - 1]
    r0 = np.log1p(np.expm1(dz) * (1 - p[-1] / soft) / (1 - p[-1])) / dz
    levels = 1 + np.count_nonzero(np.diff(ell))
    if levels == 2 or a @ expit(h - r0 * delta) - beta <= 1e-14:
        # A gap below the numerical root tolerance cannot certify a strict gain.
        return r0, r0, p, r0, p
    rm = brentq(lambda r: a @ expit(h - r * delta) - beta, 0, 1, xtol=1e-14)
    m = expit(h - rm * delta)
    if levels == 3 or drop == 0:
        return r0, rm, m, r0, p
    stop = rm
    if drop is not None:
        assert drop > 0 and soft <= .5
        h = logit(np.minimum(p[-1], p + drop))
        capacity = lambda r: a @ expit(ceiling(delta, h, r)) - beta
        if capacity(rm) < -1e-14:
            stop = brentq(capacity, r0, rm, xtol=1e-14)

    def gap(r):
        x = upper(delta, a, h, beta, r)
        return a @ ((x - p) * (x + p - 2 * beta))

    # P2 lies strictly inside the feasible variance range here unless rounded.
    if gap(r0) <= 0:
        return r0, rm, m, r0, p
    rv = brentq(gap, r0, stop, xtol=1e-13)
    return r0, rm, m, rv, upper(delta, a, h, beta, rv)
