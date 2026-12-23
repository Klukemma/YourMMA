"""C1-18: one shared way to take the bookmaker's margin out of a full price set.

A book's inverse prices pi_i = 1 / decimal_i add up to more than 1 (the book,
1 + its margin). Each method below turns them into chances that add up to 1:

  proportional  pi_i / sum(pi)                       - what every file here uses
  additive      pi_i - (sum(pi) - 1) / n              - the margin taken equally from
                                                        each of the n outcomes
                                                        (sameday_backtest.equal_margin)
  power         pi_i ** k, k such that they add to 1
  shin          Shin's (1993) chances: the margin assumed to come from a share z
                of insiders' money, which falls more heavily on longshots:
                p_i = (sqrt(z^2 + 4 (1 - z) pi_i^2 / sum(pi)) - z) / (2 (1 - z)),
                z such that they add to 1

Proportional removal reads a longshot's chance generously and a favourite's
meanly; additive, power and Shin all take more of the margin from the
longshot. Which reads the outcomes best is an empirical question,
answered once by experiments/devig_test.py (pre-registered). Nothing here
changes a ticket: the v1 and v2 rules keep the proportional chance they were
measured with (sameday.py), and another method reaches a rule only through
that rule's own new version.

ADDITIVE AT A LONG PRICE. Taking an equal share of the margin from every
outcome can leave a long outcome with a chance at or under zero (its inverse
price smaller than the share). Such a chance is floored at ADDITIVE_FLOOR and
the set renormalised; `additive_floored` says how many rows that touched.
"""

from __future__ import annotations

import math

import numpy as np

METHODS = ("proportional", "additive", "power", "shin")
ADDITIVE_FLOOR = 1e-3
_ITER = 80          # bisection steps: the bracket shrinks by 2**-80, far below float noise


def _as_matrix(pi):
    """A float matrix of inverse prices, one row per event, NaN where an
    event has fewer outcomes than the widest one (ignored in every sum)."""
    a = np.asarray(pi, dtype=float)
    return a.reshape(1, -1) if a.ndim == 1 else a


def _bisect(f, lo, hi, n):
    """Vectorised bisection for a decreasing f on [lo, hi] (arrays of n)."""
    lo = np.full(n, float(lo))
    hi = np.full(n, float(hi))
    for _ in range(_ITER):
        mid = (lo + hi) / 2
        above = f(mid) > 1.0
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return (lo + hi) / 2


def proportional(pi):
    pi = _as_matrix(pi)
    return pi / np.nansum(pi, axis=1, keepdims=True)


def additive(pi):
    pi = _as_matrix(pi)
    n = np.sum(~np.isnan(pi), axis=1, keepdims=True)
    p = pi - (np.nansum(pi, axis=1, keepdims=True) - 1.0) / n
    p = np.where(np.isnan(pi), np.nan, np.maximum(p, ADDITIVE_FLOOR))
    return p / np.nansum(p, axis=1, keepdims=True)


def additive_floored(pi):
    """How many rows' additive chances needed the floor."""
    pi = _as_matrix(pi)
    n = np.sum(~np.isnan(pi), axis=1, keepdims=True)
    p = pi - (np.nansum(pi, axis=1, keepdims=True) - 1.0) / n
    return int(np.sum(np.nanmin(np.where(np.isnan(pi), np.inf, p), axis=1) < ADDITIVE_FLOOR))


def power(pi):
    """pi ** k with k found by bisection so each row adds to 1. A row whose
    book is under 1 (no margin) gets k < 1; the bracket allows both."""
    pi = _as_matrix(pi)
    logs = np.log(pi)

    def total(k):
        return np.nansum(np.exp(logs * k[:, None]), axis=1)
    k = _bisect(total, 0.05, 50.0, len(pi))
    return np.exp(logs * k[:, None])


def shin_z(pi):
    """Shin's z for each row (0 for a book with no margin)."""
    pi = _as_matrix(pi)
    book = np.nansum(pi, axis=1)

    def total(z):
        zz = z[:, None]
        return np.nansum((np.sqrt(zz ** 2 + 4 * (1 - zz) * pi ** 2 / book[:, None]) - zz) / (2 * (1 - zz)), axis=1)
    z = _bisect(total, 0.0, 0.999, len(pi))
    return np.where(book > 1.0, z, 0.0)


def shin(pi):
    pi = _as_matrix(pi)
    book = np.nansum(pi, axis=1, keepdims=True)
    z = shin_z(pi)[:, None]
    p = (np.sqrt(z ** 2 + 4 * (1 - z) * pi ** 2 / book) - z) / (2 * (1 - z))
    # z = 0 (no margin): Shin's formula gives pi / sqrt(book); the book is
    # then at or under 1, and the proportional chance is the honest reading.
    return np.where(z > 0, p, pi / book)


_BY_NAME = {"proportional": proportional, "additive": additive, "power": power, "shin": shin}


def devig_matrix(pi, method):
    """Chances for a matrix of inverse prices (rows = events, NaN = no such
    outcome), by `method` (METHODS)."""
    if method not in _BY_NAME:
        raise ValueError(f"unknown method {method!r}: one of {METHODS}")
    return _BY_NAME[method](pi)


def devig(prices, method="proportional"):
    """One event's chances from its full set of DECIMAL prices, in order.
    Raises on a price at or under 1.0 or a set with fewer than two prices."""
    ps = [float(p) for p in prices]
    if len(ps) < 2 or any(not math.isfinite(p) or p <= 1.0 for p in ps):
        raise ValueError(f"a full price set needs two or more decimal prices above 1.0: {prices!r}")
    return [float(x) for x in devig_matrix([1.0 / p for p in ps], method)[0]]


def two_way_from_pick(decimal, p_market):
    """The full two-way price set (pick, other) a leg file's row implies:
    its own price and its proportional no-vig chance give the book
    1 / (decimal x p_market), so the other side's inverse price is the book
    less the pick's. None when that leaves no price."""
    book = 1.0 / (float(decimal) * float(p_market))
    other = book - 1.0 / float(decimal)
    if not (other > 0):
        return None
    return float(decimal), 1.0 / other
