"""The least-squares slope of y on x with a cluster-robust standard error
(the sandwich, with the G/(G-1) small-sample factor), for tests whose rows
share a week or a matchday. Used by G1-05's forward tests and G1-07's
calibration checks; one copy so the two read the same arithmetic.

    slope(x, y, clusters, intercept=True) -> {"n", "clusters", "slope",
        "se", "z", "intercept"}
"""
import math

import numpy as np


def slope(x, y, clusters, intercept=True):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    g = np.asarray(clusters)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, g = x[ok], y[ok], g[ok]
    n = len(x)
    groups = sorted(set(g.tolist()), key=str)
    if n < 3 or len(groups) < 2:
        return {"n": int(n), "clusters": len(groups), "slope": None, "se": None, "z": None, "intercept": None}
    X = np.column_stack([np.ones(n), x]) if intercept else x[:, None]
    bread = np.linalg.pinv(X.T @ X)
    beta = bread @ X.T @ y
    e = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for k in groups:
        s = X[g == k].T @ e[g == k]
        meat += np.outer(s, s)
    G = len(groups)
    cov = bread @ meat @ bread * (G / (G - 1))
    j = 1 if intercept else 0
    se = math.sqrt(cov[j, j]) if cov[j, j] > 0 else None
    b = float(beta[j])
    return {"n": int(n), "clusters": G, "slope": b, "se": se, "z": b / se if se else None,
            "intercept": float(beta[0]) if intercept else None}
