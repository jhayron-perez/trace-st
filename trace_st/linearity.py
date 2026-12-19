"""Local linearity check of the lag-1 regression at one tracing step.

At a step, the child at t is regressed on the lag-1 parents selected by the engine. The parents are collapsed
into their direction groups (the (parent variable, sign, direction cluster) groups used to move the trajectory):
each group is the |coefficient|-weighted mean of its parents. The linear model on the group means is compared
with the same model plus cubic B-splines of every group mean and all pairwise products of the group means.
The adjusted R^2 gain of the second over the first is the measure of non-linearity; a gain near zero means the
linear model is adequate at that step. Can be used as a routine check on any run.
"""
from __future__ import annotations

import numpy as np


def _standardize(a):
    a = np.asarray(a, float)
    s = a.std(axis=0)
    s = np.where(s < 1e-12, 1.0, s)
    return (a - a.mean(axis=0)) / s


def _fit(D, y):
    beta, _, rank, _ = np.linalg.lstsq(D, y, rcond=None)
    return float(np.sum((y - D @ beta) ** 2)), int(rank)


def _stats(rss, p, y):
    n = len(y)
    tss = float(np.sum((y - y.mean()) ** 2))
    adj = 1 - (1 - (1 - rss / tss)) * (n - 1) / max(n - p, 1)
    bic = n * np.log(max(rss, 1e-300) / n) + p * np.log(n)
    return adj, bic


def group_linearity_gain(X, y, coef, labels, *, df=4, g_max=6, min_resid_df=10):
    """Adjusted R^2 gain of splines and pairwise products over the linear model, at group level.

    X : (n, n_parents) lag-1 values of the selected parents; y : (n,) child at t;
    coef : (n_parents,) link strengths; labels : (n_parents,) direction-group id of each parent (-1 = none).
    The number of groups used is reduced from min(g_max, n_groups) until the residual degrees of freedom are
    at least min_resid_df. Returns a dict (adjr2_linear, adjr2_spline, gain, dbic, groups_used), or None if
    no group model can be fitted.
    """
    import patsy

    X = np.asarray(X, float)
    y = _standardize(np.asarray(y, float)[:, None])[:, 0]
    absb = np.abs(np.asarray(coef, float))
    labels = np.asarray(labels, int)
    n = len(y)
    groups = []
    for g in np.unique(labels[labels >= 0]):
        m = labels == g
        groups.append((float(absb[m].sum()), (X[:, m] * absb[m]).sum(axis=1) / absb[m].sum()))
    groups.sort(key=lambda t: -t[0])
    for k in range(min(g_max, len(groups)), 0, -1):
        gms = [_standardize(gm[:, None])[:, 0] for _, gm in groups[:k]]
        gms = [g for g in gms if np.std(g) > 1e-12]
        if not gms:
            continue
        D1 = np.column_stack([np.ones(n)] + [g[:, None] for g in gms])
        cols = [np.asarray(patsy.dmatrix(f"bs(x, df={int(df)}, degree=3) - 1", {"x": g})) for g in gms]
        cols += [(gms[a] * gms[b])[:, None] for a in range(len(gms)) for b in range(a + 1, len(gms))]
        D3 = np.column_stack([D1] + cols)
        rss1, p1 = _fit(D1, y)
        rss3, p3 = _fit(D3, y)
        if n - p3 >= min_resid_df:
            a1, b1 = _stats(rss1, p1, y)
            a3, b3 = _stats(rss3, p3, y)
            return dict(adjr2_linear=a1, adjr2_spline=a3, gain=a3 - a1, dbic=b1 - b3, groups_used=k)
    return None
