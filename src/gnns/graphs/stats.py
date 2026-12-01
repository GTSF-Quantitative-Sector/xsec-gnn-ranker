"""Vectorized statistics shared by graph builders."""

import warnings
from collections.abc import Callable
from datetime import datetime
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


CENTRALITY = ("degree", "strength", "eigenvector")


def centrality(pcorr: np.ndarray, kind: str, used: np.ndarray | None = None) -> np.ndarray:
    """[nodes] a node's centrality in the partial-correlation graph (weights |pcorr|).

    degree: share of the other nodes in the estimate (`used`, default all) it links to, so
    nodes left out for missing data don't lower everyone's degree. strength: sum of its
    |pcorr|. eigenvector: the leading eigenvector of |pcorr|, scaled to a maximum of 1 (all
    0 without edges; on a disconnected graph it covers the strongest component only).
    """
    a = np.abs(pcorr)
    np.fill_diagonal(a, 0.0)
    n = len(a)
    if kind == "degree":
        others = (n if used is None else int(np.sum(used))) - 1
        return (a > 0).sum(axis=1) / max(others, 1)
    if kind == "strength":
        return a.sum(axis=1)
    if kind == "eigenvector":
        if not a.any():
            return np.zeros(n)
        leading = np.abs(np.linalg.eigh(a)[1][:, -1])
        return leading / leading.max()
    raise ValueError(f"unknown centrality {kind!r}; valid: {list(CENTRALITY)}")


def rewire_edges(
    src: np.ndarray, dst: np.ndarray, rng: np.random.Generator, swaps_per_edge: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """A random graph with the same degrees: undirected edges `src[k] - dst[k]` after
    repeated double edge swaps, (a, b), (c, d) -> (a, d), (c, b), skipping any that would
    make a self loop or a repeated pair (Maslov and Sneppen 2002). Slot k keeps its place,
    so values stored per slot (weights, signs) move with it: same degrees, same values,
    random pairs. The null model for "does the graph's structure carry signal?"."""
    a, b = src.astype(np.int64).copy(), dst.astype(np.int64).copy()
    m = len(a)
    if m < 2:
        return a, b
    pairs = {(min(x, y), max(x, y)) for x, y in zip(a.tolist(), b.tolist(), strict=True)}
    picks = rng.integers(m, size=(swaps_per_edge * m, 2))
    flips = rng.random(swaps_per_edge * m) < 0.5
    for (e, f), flip in zip(picks.tolist(), flips.tolist(), strict=True):
        if e == f:
            continue
        x, y = int(a[e]), int(b[e])
        u, v = (int(b[f]), int(a[f])) if flip else (int(a[f]), int(b[f]))
        new1, new2 = (min(x, v), max(x, v)), (min(u, y), max(u, y))
        if x == v or u == y or new1 in pairs or new2 in pairs:
            continue
        pairs -= {(min(x, y), max(x, y)), (min(u, v), max(u, v))}
        pairs |= {new1, new2}
        a[e], b[e], a[f], b[f] = x, v, u, y
    return a, b


def date_rng(t: datetime) -> np.random.Generator:
    """A generator seeded by the date alone, so a random control is the same in every run
    and never depends on data after `t`."""
    return np.random.default_rng(int(t.timestamp()))


def neighbor_momentum(pcorr: np.ndarray, closes: np.ndarray, bars: int) -> np.ndarray:
    """[nodes] each node's neighbors' return over the last `bars` bars of `closes` [bars,
    nodes], averaged with weights pcorr_ij / sum_j |pcorr_ij|, so a negatively linked
    neighbor's rise counts as a fall ("network momentum", Pu et al. 2023). A neighbor
    without that return drops out; a node with no neighbor left gets NaN."""
    mom = (
        closes[-1] / closes[-1 - bars] - 1
        if len(closes) > bars
        else np.full(closes.shape[1], np.nan)
    )
    w = np.where(np.isfinite(mom)[None, :], pcorr, 0.0)
    total = np.abs(w).sum(axis=1)
    return np.where(total > 0, (w @ np.nan_to_num(mom)) / np.where(total > 0, total, 1.0), np.nan)


def lead_lag_signal(
    rets: np.ndarray, src: np.ndarray, dst: np.ndarray, lags: int
) -> tuple[np.ndarray, np.ndarray]:
    """(signal, lag) per follower from lagged cross-correlations: the statistical baseline
    for the learned lead-lag model (Bennett, Cucuringu and Reinert 2022 build their lead-lag
    network the same way).

    `rets` [bars, nodes] (NaN gaps); edges `src` (leader) -> `dst` (follower). For each edge
    and d = 1 .. `lags`: c(d) = correlation of the follower's return with the leader's return
    d bars earlier (standardized over the window, gaps 0). The edge's lag is the d with the
    largest |c|, and its value is the leader's move since then (its last d returns, summed),
    the move the follower has not made yet. signal = sum c * move / sum |c| over the
    follower's edges; lag = the |c|-weighted mean lag. NaN for a node without edges.
    """
    n_bars, n = rets.shape
    finite = np.isfinite(rets)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
        mean, sd = np.nanmean(rets, axis=0), np.nanstd(rets, axis=0)
    z = np.where(finite & (sd > 0), (rets - mean) / np.where(sd > 0, sd, 1.0), 0.0)
    c = np.stack(
        [(z[d:, dst] * z[:-d, src]).sum(axis=0) / (n_bars - d) for d in range(1, lags + 1)]
    )
    best = np.abs(c).argmax(axis=0)  # lag - 1, per edge
    c_best = c[best, np.arange(len(src))]
    since = np.cumsum(np.where(finite, rets, 0.0)[::-1], axis=0)  # since[k - 1]: last k returns
    move = since[best, src]
    weight = np.bincount(dst, weights=np.abs(c_best), minlength=n)
    has = weight > 0
    signal = np.bincount(dst, weights=c_best * move, minlength=n) / np.where(has, weight, 1.0)
    lag = np.bincount(dst, weights=np.abs(c_best) * (best + 1), minlength=n) / np.where(
        has, weight, 1.0
    )
    return np.where(has, signal, np.nan), np.where(has, lag, np.nan)


class PartialCorr(NamedTuple):
    pcorr: np.ndarray  # [N, N] partial correlations, zero diagonal; 0 = no edge
    corr: np.ndarray  # [N, N] the correlation matrix graphical lasso started from
    used: np.ndarray  # [N] bool: columns that entered the estimate (others are all 0)
    solver: str  # "cd" (sklearn), "admm" or "admm-unconverged" (glasso_precision)


Solve = Callable[[np.ndarray, float, int], tuple[np.ndarray, str]]  # (emp, alpha, returns)


def glasso_partial_corr(
    rets: np.ndarray, alpha: float, min_coverage: float, solve: Solve | None = None
) -> PartialCorr:
    """Sparse partial correlations of the columns of `rets` [bars, nodes] by graphical lasso.

    A column enters if at least `min_coverage` of its rows are finite and it has variance.
    Each is standardized over its finite rows and its gaps set to 0 (the mean), so the input
    is a correlation matrix and `alpha` does not depend on volatility. `solve(emp, alpha,
    returns)` gives the precision matrix and the solver used: `glasso_precision` by
    default, or a cached version of it (`gnns.graphs.cache`).
    """
    solve = solve or glasso_precision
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
        return PartialCorr(pcorr, corr, used, "cd")

    sub = rets[:, used]
    z = np.where(np.isfinite(sub), (sub - np.nanmean(sub, axis=0)) / sd[used], 0.0)
    gram = z.T @ z
    d = np.sqrt(np.diag(gram))
    emp = gram / np.outer(d, d)

    p, solver = solve(emp, alpha, n_bars)
    dp = np.sqrt(np.diag(p))
    sub_pcorr = -p / np.outer(dp, dp)
    np.fill_diagonal(sub_pcorr, 0.0)
    idx = np.flatnonzero(used)
    pcorr[np.ix_(idx, idx)] = sub_pcorr
    corr[np.ix_(idx, idx)] = emp
    return PartialCorr(pcorr, corr, used, solver)


def glasso_precision(emp: np.ndarray, alpha: float, returns: int) -> tuple[np.ndarray, str]:
    """(precision, solver) for the correlation matrix `emp` of `returns` rows: symmetric,
    exact zeros off the graph. solver: "cd", "admm" or "admm-unconverged".

    With fewer nodes than returns (11 sector ETFs, 60 returns), sklearn's coordinate
    descent goes first: fast, and it converges on all but 2 of about 3,300 ETF windows at
    1,000 iterations and inner tolerance 1e-6 (its defaults failed on a third of them). With
    as many nodes as returns or more (500 stocks, 60 to 120 returns) `emp` is singular and
    coordinate descent breaks down at most alphas, sometimes only after all its iterations
    (minutes at 500 names), so `glasso_admm` goes first there, and is the fallback anywhere
    coordinate descent fails. Both solve the same problem at the same alpha.
    """
    if len(emp) < returns:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                _, precision = graphical_lasso(emp, alpha, max_iter=1000, enet_tol=1e-6)
            return (precision + precision.T) / 2, "cd"
        except (FloatingPointError, ConvergenceWarning):
            pass
    precision, converged = glasso_admm(emp, alpha)
    return (precision + precision.T) / 2, "admm" if converged else "admm-unconverged"


def glasso_admm(
    emp: np.ndarray, alpha: float, tol: float = 1e-5, max_iter: int = 5000, relax: float = 1.6
) -> tuple[np.ndarray, bool]:
    """(precision, converged): graphical lasso by ADMM (Boyd et al. 2011, section 6.5).

    Minimizes -log det P + tr(emp P) + alpha * sum_{i != j} |P_ij|, sklearn's objective, so
    where both converge they agree (same zeros, values within about 1e-4 relative, tested).
    Each step is one eigendecomposition, so it can't break down on a singular `emp`. `rho`
    adapts to balance the residuals (section 3.4.1); over-relaxation `relax` (section
    3.4.3) cut iterations by about 40% at 250 names (118 to 73 at alpha 0.2) with the same
    graph. Returns the sparse iterate, symmetric with exact zeros.
    """
    n = len(emp)
    off = ~np.eye(n, dtype=bool)
    zm, u, rho = np.eye(n), np.zeros((n, n)), 1.0
    for _ in range(max_iter):
        w, q = np.linalg.eigh(rho * (zm - u) - emp)
        x = (q * ((w + np.sqrt(w * w + 4 * rho)) / (2 * rho))) @ q.T
        xr = relax * x + (1 - relax) * zm
        previous, v = zm, xr + u
        zm = np.where(off, np.sign(v) * np.maximum(np.abs(v) - alpha / rho, 0.0), v)
        u = u + xr - zm
        primal, dual = np.linalg.norm(x - zm), rho * np.linalg.norm(zm - previous)
        scale = max(np.linalg.norm(x), np.linalg.norm(zm))
        if primal < tol * scale and dual < tol * np.linalg.norm(rho * u):
            return zm, True
        if primal > 10 * dual:
            rho, u = 2 * rho, u / 2
        elif dual > 10 * primal:
            rho, u = rho / 2, 2 * u
    return zm, False
