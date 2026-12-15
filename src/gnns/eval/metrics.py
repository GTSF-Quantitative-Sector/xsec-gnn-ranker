"""Evaluator metrics on a predictions table (timestamp, ticker, score, fwd_return, ...).

Predictions keep ranked nodes without a label (null `fwd_return`, docs/CONTRACTS.md,
"Labels"); every metric here drops them first, so it is computed on labeled nodes only.
"""

import math
from collections.abc import Sequence
from datetime import datetime

import numpy as np
import polars as pl
from scipy import stats

TRADING_DAYS = 252  # per year; the only calendar constant (docs/CONTRACTS.md, "Time and units")


def labeled(pred: pl.DataFrame) -> pl.DataFrame:
    """Rows with a forward return."""
    return pred.filter(pl.col("fwd_return").is_not_null() & pl.col("fwd_return").is_not_nan())


def daily_ic(pred: pl.DataFrame, against: str = "fwd_return") -> pl.DataFrame:
    """Spearman rank IC between score and forward return (or another column, e.g. the
    training `target`) at each timestamp."""
    return (
        labeled(pred)
        .group_by("timestamp")
        .agg(ic=pl.corr("score", against, method="spearman"))
        .filter(pl.col("ic").is_finite())
        .sort("timestamp")
    )


def fold_ic(pred: pl.DataFrame) -> pl.DataFrame:
    """(fold, mean_ic): mean IC of each fold's test dates (`pred` has a `fold` column)."""
    return (
        daily_ic(pred)
        .join(pred.select("timestamp", "fold").unique(), on="timestamp")
        .group_by("fold")
        .agg(mean_ic=pl.col("ic").mean().cast(pl.Float64))
        .sort("fold")
    )


def bars_per_year(bar: str) -> float:
    """Bars in a trading year for a bar size: the only calendar-aware step (CONTRACTS.md)."""
    n, unit = int(bar[:-1]), bar[-1]
    if unit == "d":
        return TRADING_DAYS / n
    if unit == "m":
        return 390 / n * TRADING_DAYS  # regular session: 390 minutes per day
    raise ValueError(f"unknown bar size {bar!r}; expected <int>d or <int>m")


def ic_summary(ic: pl.DataFrame, periods_per_year: float = math.nan) -> dict[str, float]:
    """Mean IC, its t-stat, annualized ICIR, per-date standard deviation, hit rate, number
    of dates.

    icir_annual = mean / std of per-date IC, times sqrt(rebalances per year): comparable
    across horizons. ic_t = icir_annual * sqrt(years of dates), its significance.
    """
    v = ic["ic"].to_numpy()
    if len(v) < 2:
        nan = math.nan
        keys = ("mean_ic", "ic_t", "icir_annual", "ic_sd", "hit_rate")
        return dict.fromkeys(keys, nan) | {"n_dates": len(v)}
    sd = v.std(ddof=1)
    icir = v.mean() / sd if sd > 0 else math.nan
    return {
        "mean_ic": float(v.mean()),
        "ic_t": float(icir * math.sqrt(len(v))),
        "icir_annual": float(icir * math.sqrt(periods_per_year)),
        "ic_sd": float(sd),
        "hit_rate": float((v > 0).mean()),
        "n_dates": len(v),
    }


def _rank_desc() -> pl.Expr:
    return pl.col("score").rank("ordinal", descending=True).over("timestamp")


def quantile_returns(pred: pl.DataFrame, quantiles: int) -> pl.DataFrame:
    """(timestamp, quantile, ret): mean forward return per score quantile; 1 = top scores."""
    n = pl.len().over("timestamp")
    return (
        labeled(pred)
        .with_columns(quantile=((_rank_desc() - 1) * quantiles // n + 1).cast(pl.Int64))
        .group_by("timestamp", "quantile")
        .agg(ret=pl.col("fwd_return").mean())
        .sort("timestamp", "quantile")
    )


def quantile_summary(pred: pl.DataFrame, quantiles: int) -> dict[str, float]:
    """How returns line up with the score quantiles.

    `quantile_corr`: rank correlation between quantile and its mean return over dates, 1 =
    returns rise at every step from the bottom quantile to the top one. `spread_mean`,
    `spread_t`: the top 10% of names minus the bottom 10% per date (the quantiles nearest
    that: 2 of 20, 1 of 10 or 11), its mean and t-stat.
    """
    q = quantile_returns(pred, quantiles)
    means = q.group_by("quantile").agg(pl.col("ret").mean()).sort("quantile")
    tail = max(1, round(quantiles / 10))
    top = pl.col("ret").filter(pl.col("quantile") <= tail).mean()
    bottom = pl.col("ret").filter(pl.col("quantile") > quantiles - tail).mean()
    spread = q.group_by("timestamp").agg(s=top - bottom)["s"].drop_nulls().to_numpy()
    corr = stats.spearmanr(-means["quantile"].to_numpy(), means["ret"].to_numpy()).statistic
    return {
        "quantile_corr": float(corr),
        "spread_mean": float(spread.mean()) if len(spread) else math.nan,
        "spread_t": t_stat(spread),
    }


def t_stat(v: np.ndarray) -> float:
    """t-stat of the mean of `v` against 0."""
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return float(v.mean() / sd * math.sqrt(len(v))) if sd > 0 else math.nan


def paired_folds(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """`a` minus `b`, one value per fold each (average seeds within a fold first: they share
    its data): mean difference, its standard error, 95% CI (Student t, folds - 1 degrees of
    freedom), t-stat, and the folds where `a` is higher."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError(f"a paired comparison needs at least 2 folds, got {n}")
    se = float(d.std(ddof=1) / math.sqrt(n))
    half = float(stats.t.ppf(0.975, n - 1)) * se
    mean = float(d.mean())
    return {
        "diff": mean,
        "se": se,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "t": t_stat(d),
        "folds_won": int((d > 0).sum()),
        "folds": n,
    }


def seed_average(preds: list[pl.DataFrame]) -> pl.DataFrame:
    """One predictions table whose score is the mean over seeds of each name's percentile
    rank on its date. Ranks, because models' raw scores have no common scale. Every table
    must score the same names on the same dates."""
    key = ["timestamp", "ticker"]
    rank = (pl.col("score").rank("average") / pl.len()).over("timestamp")
    base = preds[0].sort(key)
    scores = []
    for p in preds:
        p = p.sort(key)
        if not p.select(key).equals(base.select(key)):
            raise ValueError("the seeds' predictions don't cover the same names and dates")
        scores.append(p.select(score=rank)["score"].to_numpy())
    return base.with_columns(score=pl.Series(np.mean(scores, axis=0)))


def outside(pred: pl.DataFrame, periods: list[tuple[datetime, datetime]]) -> pl.DataFrame:
    """Rows dated outside every (start, end) period, inclusive. With the search folds'
    validation periods: the test dates that never helped choose a setting."""
    t = pl.col("timestamp")
    return pred.filter(~pl.any_horizontal(pl.lit(False), *(t.is_between(a, b) for a, b in periods)))


def top_k_returns(pred: pl.DataFrame, k: int) -> pl.DataFrame:
    """(timestamp, ret): equal-weight mean forward return of the k highest scores."""
    return (
        labeled(pred)
        .filter(_rank_desc() <= k)
        .group_by("timestamp")
        .agg(ret=pl.col("fwd_return").mean())
        .sort("timestamp")
    )


def cross_sectional_corr(feats: pl.DataFrame, names: list[str]) -> np.ndarray:
    """[F, F] Spearman correlation of each feature pair across nodes on each date, averaged
    over dates: how similar two inputs look to a model that sees ranks within a date."""
    m = np.eye(len(names))
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            per_date = feats.group_by("timestamp").agg(c=pl.corr(a, names[j], method="spearman"))
            m[i, j] = m[j, i] = per_date["c"].drop_nans().drop_nulls().mean()  # type: ignore[assignment]
    return m


def universe_returns(pred: pl.DataFrame) -> pl.DataFrame:
    """(timestamp, ret): equal-weight mean forward return of every scored node."""
    return (
        labeled(pred).group_by("timestamp").agg(ret=pl.col("fwd_return").mean()).sort("timestamp")
    )
