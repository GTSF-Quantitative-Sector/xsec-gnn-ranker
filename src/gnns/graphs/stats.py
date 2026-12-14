"""Vectorized statistics shared by graph builders."""

import numpy as np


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


def market_model(rets: np.ndarray, market: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(beta [N], residual std [N]) of each column of `rets` [bars, N] regressed, with an
    intercept, on `market` [bars], over the bars where both are finite.

    NaN where fewer than half the bars (or fewer than 3) are usable, so a mostly missing
    window gives no estimate rather than a noisy one, or where the market didn't move.
    """
    m = np.isfinite(rets) & np.isfinite(market)[:, None]
    n = m.sum(0)
    y = np.where(m, rets, 0.0)
    x = np.where(m, np.where(np.isfinite(market), market, 0.0)[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(m, x - x.sum(0) / n, 0.0)
        y = np.where(m, y - y.sum(0) / n, 0.0)
        beta = (x * y).sum(0) / (x * x).sum(0)
        resid = y - beta * x
        idio = np.sqrt((resid * resid).sum(0) / (n - 2))
    bad = (n < max(3, len(rets) / 2)) | ~np.isfinite(beta)
    return np.where(bad, np.nan, beta), np.where(bad, np.nan, idio)
