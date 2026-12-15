"""FeatureEngine: shared equity node features, computed over a whole price panel at once.

Windows count positions on the bar axis (docs/CONTRACTS.md), so each ticker is first
spread onto the full axis, with missing bars as nulls.
"""

import logging
from collections.abc import Callable

import polars as pl

log = logging.getLogger(__name__)


def momentum(bars: int, skip: int = 0) -> pl.Expr:
    """Return from `bars` bars ago to `skip` bars ago, e.g. bars 252, skip 21 = the classic
    12-month momentum that leaves out the last month."""
    if not 0 <= skip < bars:
        raise ValueError(f"momentum: skip must be in [0, bars), got bars={bars}, skip={skip}")
    return pl.col("close").shift(skip) / pl.col("close").shift(bars) - 1


def volatility(bars: int) -> pl.Expr:
    """Standard deviation of 1-bar returns over the last `bars` bars."""
    return (pl.col("close") / pl.col("close").shift(1) - 1).rolling_std(bars)


def high_distance(bars: int) -> pl.Expr:
    """Close relative to the highest close of the last `bars` bars: 0 at the high, negative
    below it. Missing bars are skipped, so one halt does not empty the window."""
    return pl.col("close") / pl.col("close").rolling_max(bars, min_samples=1) - 1


def max_return(bars: int) -> pl.Expr:
    """Largest 1-bar return of the last `bars` bars (missing ones skipped)."""
    return (pl.col("close") / pl.col("close").shift(1) - 1).rolling_max(bars, min_samples=1)


def _mean(x: pl.Expr, bars: int) -> pl.Expr:
    """Mean over the last `bars` bars, missing ones skipped; null unless half are there."""
    return x.rolling_mean(bars, min_samples=(bars + 1) // 2)


def _std(bars: int) -> pl.Expr:
    return pl.col("close").rolling_std(bars, min_samples=max(2, (bars + 1) // 2))


def bollinger_position(bars: int) -> pl.Expr:
    """Standard deviations of the close above its `bars`-bar average: the classic Bollinger
    Bands are at +2 and -2."""
    return (pl.col("close") - _mean(pl.col("close"), bars)) / _std(bars)


def bollinger_width(bars: int) -> pl.Expr:
    """Standard deviation of the close over its `bars`-bar average (the band width / 4)."""
    return _std(bars) / _mean(pl.col("close"), bars)


def vwap_distance(bars: int) -> pl.Expr:
    """Close relative to the volume-weighted average price of the last `bars` bars, each
    bar's price taken as (high + low + close) / 3."""
    typical = (pl.col("high") + pl.col("low") + pl.col("close")) / 3
    vwap = _mean(typical * pl.col("volume"), bars) / _mean(pl.col("volume"), bars)
    return pl.col("close") / vwap - 1


def macd_histogram(fast: int, slow: int, signal: int) -> pl.Expr:
    """MACD (`fast` minus `slow` exponential average) minus its `signal`-bar exponential
    average, over the close so stocks are comparable."""
    if not 0 < fast < slow:
        raise ValueError(f"macd_histogram: fast must be in (0, slow), got {fast}, {slow}")
    close = pl.col("close")
    macd = close.ewm_mean(span=fast, ignore_nulls=True) - close.ewm_mean(
        span=slow, ignore_nulls=True
    )
    return (macd - macd.ewm_mean(span=signal, ignore_nulls=True)) / close


def chaikin_flow(bars: int) -> pl.Expr:
    """Chaikin money flow: where each of the last `bars` bars closed within its range (-1 at
    the low, +1 at the high, 0 if it had no range), averaged with volume as the weight."""
    high, low, close = pl.col("high"), pl.col("low"), pl.col("close")
    place = pl.when(high == low).then(0.0).otherwise((2 * close - high - low) / (high - low))
    return _mean(place * pl.col("volume"), bars) / _mean(pl.col("volume"), bars)


def ma_ratio(fast: int, slow: int) -> pl.Expr:
    """`fast`-bar average close relative to the `slow`-bar one: above 0 in an uptrend."""
    if not 0 < fast < slow:
        raise ValueError(f"ma_ratio: fast must be in (0, slow), got {fast}, {slow}")
    return _mean(pl.col("close"), fast) / _mean(pl.col("close"), slow) - 1


FEATURES: dict[str, Callable[..., pl.Expr]] = {
    "momentum": momentum,
    "volatility": volatility,
    "high_distance": high_distance,
    "max_return": max_return,
    "bollinger_position": bollinger_position,
    "bollinger_width": bollinger_width,
    "vwap_distance": vwap_distance,
    "macd_histogram": macd_histogram,
    "chaikin_flow": chaikin_flow,
    "ma_ratio": ma_ratio,
}


def longest_window(specs: list[dict]) -> int:
    """Bars the longest of these entries needs. For `macd_histogram`, whose averages never
    fully forget, that is `slow + signal`: the usual warm-up."""
    return max(s.get("bars", 0) or s.get("slow", 0) + s.get("signal", 0) for s in specs)


def column_names(specs: list[dict]) -> list[str]:
    """Output column of each feature entry, e.g. {name: momentum, bars: 20} -> momentum_20."""
    return ["_".join([s["name"], *(str(v) for k, v in s.items() if k != "name")]) for s in specs]


def compute(prices: pl.DataFrame, cfg: dict) -> pl.DataFrame:
    """One row per eligible (timestamp, ticker), one column per configured feature."""
    specs, min_history = cfg["list"], cfg["min_history_bars"]
    if unknown := sorted({s["name"] for s in specs} - FEATURES.keys()):
        raise ValueError(f"unknown features {unknown}; valid: {sorted(FEATURES)}")
    if min_history < (longest := longest_window(specs)):
        raise ValueError(f"min_history_bars={min_history} < longest feature window {longest}")
    params = [{k: v for k, v in s.items() if k != "name"} for s in specs]
    names = column_names(specs)

    # Dense bar axis per ticker, from its first bar to its last.
    values = [c for c in ("close", "high", "low", "volume") if c in prices.columns]
    axis = prices.select(pl.col("timestamp").unique())
    span = prices.group_by("ticker").agg(
        first=pl.col("timestamp").min(), last=pl.col("timestamp").max()
    )
    dense = (
        axis.join(span, how="cross")
        .filter(pl.col("timestamp").is_between("first", "last"))
        .join(prices.select("timestamp", "ticker", *values), on=["timestamp", "ticker"], how="left")
        .sort("ticker", "timestamp")
    )

    out = (
        dense.with_columns(
            FEATURES[s["name"]](**p).over("ticker").alias(n)
            for s, p, n in zip(specs, params, names, strict=True)
        )
        .with_columns(age=pl.int_range(pl.len()).over("ticker"))
        .filter(pl.col("age") >= min_history)
        .with_columns(pl.when(pl.col(n).is_finite()).then(pl.col(n)) for n in names)
    )

    nulls = out.select(pl.col(names).null_count()).row(0, named=True)
    if any(nulls.values()):
        log.info("median-filling feature values: %s", {n: c for n, c in nulls.items() if c})
    out = out.with_columns(pl.col(n).fill_null(pl.col(n).median().over("timestamp")) for n in names)
    return out.select("timestamp", "ticker", *names).drop_nulls().sort("timestamp", "ticker")
