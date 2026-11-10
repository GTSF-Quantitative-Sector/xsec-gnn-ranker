"""Vectorized statistics shared by graph builders."""

import warnings
from typing import NamedTuple

import numpy as np
from sklearn.covariance import graphical_lasso
from sklearn.exceptions import ConvergenceWarning


def pairwise_corr(rets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of every column pair over the rows where both are finite.

    `rets` is [bars, nodes] with NaN gaps. Returns (corr [N, N], n_obs [N, N]); corr is NaN
    where undefined (fewer than 2 shared rows, or no variance).
    """
    m = np.isfinite(rets).astype(np.float64)
    x = np.where(m > 0, rets, 0.0)
    n = m.T @ m
    sx = x.T @ m  # sx[i, j]: sum of column i over rows where column j is present
    sxx = (x * x).T @ m
    sxy = x.T @ x
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sx.T / n
        var = sxx - sx**2 / n
        corr = np.clip(cov / np.sqrt(var * var.T), -1.0, 1.0)
    corr[n < 2] = np.nan
    return corr, n


def leave_one_out_mean(rets: np.ndarray) -> np.ndarray:
    """Per row, each column's market proxy: the mean of the other columns' finite values.

    `rets` is [bars, nodes] with NaN gaps; NaN where no other column has a value. Leaving
    the column out keeps a small universe (11 ETFs) from regressing a node on itself.
    """
    m = np.isfinite(rets)
    x = np.where(m, rets, 0.0)
    others = m.sum(axis=1, keepdims=True) - m
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(others > 0, (x.sum(axis=1, keepdims=True) - x) / others, np.nan)


def residualize(rets: np.ndarray, market: np.ndarray) -> np.ndarray:
    """Each column minus its OLS fit on the market, `rets - (a + b * market)`.

    `market` is [bars, nodes] (one series per column) or [bars, 1] (shared). Intercept and
    beta use the rows where both are finite; the result is NaN elsewhere, and in columns
    with fewer than 3 such rows.
    """
    market = np.broadcast_to(market, rets.shape)
    ok = np.isfinite(rets) & np.isfinite(market)
    n = ok.sum(axis=0)
    y, x = np.where(ok, rets, 0.0), np.where(ok, market, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = x.sum(axis=0) / n, y.sum(axis=0) / n
        dx = np.where(ok, x - mx, 0.0)
        var = (dx * dx).sum(axis=0)
        beta = np.where(var > 0, (dx * (y - my)).sum(axis=0) / var, 0.0)
    resid = rets - my - beta * (market - mx)
    return np.where(ok & (n >= 3), resid, np.nan)


class PartialCorr(NamedTuple):
    pcorr: np.ndarray  # [N, N] partial correlations, zero diagonal; 0 = no edge
    corr: np.ndarray  # [N, N] the correlation matrix graphical lasso started from
    used: np.ndarray  # [N] bool: columns that entered the estimate (others are all 0)
    alpha: float  # penalty actually used: the requested one, or larger if it failed


def glasso_partial_corr(
    rets: np.ndarray, alpha: float, min_coverage: float, max_iter: int = 1000
) -> PartialCorr:
    """Sparse partial correlations of the columns of `rets` [bars, nodes] by graphical lasso.

    A column enters if at least `min_coverage` of its rows are finite and it has variance.
    Each is standardized over its finite rows and its gaps set to 0 (the mean), so the input
    is a correlation matrix and `alpha` does not depend on volatility. sklearn's defaults
    (100 iterations, inner tolerance 1e-4) failed on about a third of sector-ETF windows,
    whose returns correlate around 0.6; these settings converged on all 164 test windows
    and fell back on 2 of about 3,300 snapshots in full builds. If the solver fails,
    `alpha` doubles until it converges; at `alpha >= 1` every off-diagonal entry is zero,
    which always converges.
    """
    n_bars, n = rets.shape
    finite = np.isfinite(rets)
    vals = np.where(finite, rets, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns: NaN, unused
        sd, spread = np.nanstd(vals, axis=0), np.nanmax(vals, axis=0) - np.nanmin(vals, axis=0)
    # Range, not sd, decides "no variance": a constant column's sd can round to 1e-18.
    used = (finite.sum(axis=0) >= min_coverage * n_bars) & (spread > 0)
    pcorr, corr = np.zeros((n, n)), np.zeros((n, n))
    if used.sum() < 2:
        return PartialCorr(pcorr, corr, used, alpha)

    sub = rets[:, used]
    z = np.where(np.isfinite(sub), (sub - np.nanmean(sub, axis=0)) / sd[used], 0.0)
    gram = z.T @ z
    d = np.sqrt(np.diag(gram))
    emp = gram / np.outer(d, d)

    while True:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                _, precision = graphical_lasso(emp, alpha, max_iter=max_iter, enet_tol=1e-6)
            break
        except (FloatingPointError, ConvergenceWarning):
            if alpha >= 1:
                raise
            alpha = min(2 * alpha, 1.0)

    p = (precision + precision.T) / 2
    dp = np.sqrt(np.diag(p))
    sub_pcorr = -p / np.outer(dp, dp)
    np.fill_diagonal(sub_pcorr, 0.0)
    idx = np.flatnonzero(used)
    pcorr[np.ix_(idx, idx)] = sub_pcorr
    corr[np.ix_(idx, idx)] = emp
    return PartialCorr(pcorr, corr, used, alpha)
