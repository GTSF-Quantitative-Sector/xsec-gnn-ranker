from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from gnns.data import features

CFG = {
    "min_history_bars": 3,
    "list": [{"name": "momentum", "bars": 2}, {"name": "volatility", "bars": 3}],
}


def _prices(closes: dict[str, list[float | None]]) -> pl.DataFrame:
    """Daily bars from per-ticker close lists; None means no bar that day."""
    t0 = datetime(2024, 1, 1, 16)
    rows = [
        (t0 + timedelta(days=i), ticker, c)
        for ticker, cs in closes.items()
        for i, c in enumerate(cs)
        if c is not None
    ]
    return pl.DataFrame(rows, schema=["timestamp", "ticker", "close"], orient="row")


def test_values_match_hand_calculation():
    out = features.compute(_prices({"A": [10, 11, 12, 15, 9]}), CFG)
    assert out["timestamp"].dt.day().to_list() == [4, 5]  # first 3 bars are history
    assert out["momentum_2"].to_list() == pytest.approx([15 / 11 - 1, 9 / 12 - 1])
    rets = np.array([11 / 10, 12 / 11, 15 / 12, 9 / 15]) - 1
    expected = [np.std(rets[0:3], ddof=1), np.std(rets[1:4], ddof=1)]
    assert out["volatility_3"].to_list() == pytest.approx(expected)


def _one(name: str, closes: list[float | None], **params) -> list[float]:
    """The feature's values for ticker A over every bar with enough history. Ticker B trades
    every day, so a day A misses is still on the bar axis."""
    spec = {"name": name, **params}
    cfg = {"min_history_bars": params["bars"], "list": [spec]}
    flat: list[float | None] = [1.0] * len(closes)
    out = features.compute(_prices({"A": closes, "B": flat}), cfg)
    return out.filter(pl.col("ticker") == "A")[features.column_names([spec])[0]].to_list()


def test_momentum_skip_leaves_out_the_latest_bars():
    closes: list[float | None] = [10, 11, 12, 15, 9]
    assert _one("momentum", closes, bars=3, skip=1) == pytest.approx([12 / 10 - 1, 15 / 11 - 1])
    assert _one("momentum", closes, bars=3, skip=0) == _one("momentum", closes, bars=3)
    assert features.column_names([{"name": "momentum", "bars": 3, "skip": 1}]) == ["momentum_3_1"]
    with pytest.raises(ValueError, match="skip must be in"):
        _one("momentum", closes, bars=3, skip=3)


def test_high_distance_and_max_return_match_hand_calculation():
    closes: list[float | None] = [10, 20, 12, 15, 18]
    # Highest of the last 3 closes: bar 3 -> 20, bar 4 -> 18.
    assert _one("high_distance", closes, bars=3) == pytest.approx([15 / 20 - 1, 0.0])
    assert _one("max_return", closes, bars=3) == pytest.approx([1.0, 15 / 12 - 1])


def test_high_distance_and_max_return_skip_a_missing_bar():
    closes: list[float | None] = [10, None, 12, 15, 18]
    assert _one("high_distance", closes, bars=3) == pytest.approx([0.0, 0.0])
    # The returns into and out of the missing bar don't exist; the others still count.
    assert _one("max_return", closes, bars=3) == pytest.approx([15 / 12 - 1, 15 / 12 - 1])


TECHNICAL = [
    {"name": "bollinger_position", "bars": 4},
    {"name": "bollinger_width", "bars": 4},
    {"name": "vwap_distance", "bars": 4},
    {"name": "macd_histogram", "fast": 2, "slow": 4, "signal": 2},
    {"name": "chaikin_flow", "bars": 4},
    {"name": "ma_ratio", "fast": 2, "slow": 4},
]


def _ohlcv(n: int = 30, tickers: str = "ABC") -> pl.DataFrame:
    rng = np.random.default_rng(1)
    t0 = datetime(2024, 1, 1, 16)
    rows = []
    for ticker in tickers:
        close = 100 * np.cumprod(1 + rng.normal(0, 0.02, n))
        high, low = close * (1 + rng.uniform(0, 0.02, n)), close * (1 - rng.uniform(0, 0.02, n))
        volume = rng.uniform(1e5, 1e6, n)
        for i in range(n):
            row = (close[i], high[i], low[i], volume[i])
            rows.append((t0 + timedelta(days=i), ticker, *(float(v) for v in row)))
    names = ["timestamp", "ticker", "close", "high", "low", "volume"]
    return pl.DataFrame(rows, schema=names, orient="row")


def _ewm(x: np.ndarray, span: int) -> np.ndarray:
    """Exponentially weighted mean at every bar, written out as weights."""
    keep = 1 - 2 / (span + 1)
    weights = [keep ** np.arange(i, -1, -1) for i in range(len(x))]
    return np.array([(w * x[: i + 1]).sum() / w.sum() for i, w in enumerate(weights)])


def test_technical_indicators_match_an_independent_calculation():
    prices = _ohlcv()
    out = features.compute(prices, {"min_history_bars": 6, "list": TECHNICAL})
    a = prices.filter(pl.col("ticker") == "B").sort("timestamp")
    c, h, lo, v = (a[k].to_numpy() for k in ("close", "high", "low", "volume"))
    c4, h4, l4, v4 = c[-4:], h[-4:], lo[-4:], v[-4:]
    macd = _ewm(c, 2) - _ewm(c, 4)
    expected = {
        "bollinger_position_4": (c[-1] - c4.mean()) / c4.std(ddof=1),
        "bollinger_width_4": c4.std(ddof=1) / c4.mean(),
        "vwap_distance_4": c[-1] / (((h4 + l4 + c4) / 3 * v4).sum() / v4.sum()) - 1,
        "macd_histogram_2_4_2": (macd[-1] - _ewm(macd, 2)[-1]) / c[-1],
        "chaikin_flow_4": (((c4 - l4) - (h4 - c4)) / (h4 - l4) * v4).sum() / v4.sum(),
        "ma_ratio_2_4": c[-2:].mean() / c4.mean() - 1,
    }
    last = out.filter(pl.col("ticker") == "B").sort("timestamp").row(-1, named=True)
    assert {k: last[k] for k in expected} == pytest.approx(expected)


def test_technical_indicators_are_unchanged_by_a_price_or_volume_rescale():
    # A split adjustment rescales a stock's whole history, and must not move its features.
    cfg = {"min_history_bars": 6, "list": TECHNICAL}
    prices = _ohlcv()
    scaled = prices.with_columns(pl.col("close", "high", "low") / 7, pl.col("volume") * 7)
    assert_frame_equal(features.compute(prices, cfg), features.compute(scaled, cfg))


def test_technical_indicators_have_no_lookahead():
    cfg = {"min_history_bars": 6, "list": TECHNICAL}
    prices = _ohlcv()
    cutoff = prices["timestamp"].unique().sort()[20]
    past = pl.col("timestamp") <= cutoff
    full = features.compute(prices, cfg).filter(past)
    assert_frame_equal(full, features.compute(prices.filter(past), cfg))


def test_technical_indicators_skip_a_missing_bar():
    prices = _ohlcv()
    days = prices["timestamp"].unique().sort()
    gap = prices.filter(~((pl.col("ticker") == "B") & (pl.col("timestamp") == days[-2])))
    cfg = {"min_history_bars": 6, "list": TECHNICAL}
    last = features.compute(gap, cfg).filter(
        (pl.col("ticker") == "B") & (pl.col("timestamp") == days[-1])
    )
    c = gap.filter(pl.col("ticker") == "B").sort("timestamp")["close"].to_numpy()
    # The window still spans 4 bars, so it holds the 3 closes that exist.
    assert last["bollinger_width_4"][0] == pytest.approx(c[-3:].std(ddof=1) / c[-3:].mean())


def test_chaikin_flow_counts_a_bar_without_a_range_as_zero():
    prices = _ohlcv().with_columns(high=pl.col("close"), low=pl.col("close"))
    cfg = {"min_history_bars": 6, "list": [{"name": "chaikin_flow", "bars": 4}]}
    assert features.compute(prices, cfg)["chaikin_flow_4"].unique().to_list() == [0.0]


@pytest.mark.parametrize("name", ["macd_histogram", "ma_ratio"])
def test_fast_must_be_below_slow(name):
    spec = {"name": name, "fast": 4, "slow": 4} | ({"signal": 2} if "macd" in name else {})
    with pytest.raises(ValueError, match="fast must be in"):
        features.compute(_ohlcv(), {"min_history_bars": 6, "list": [spec]})


def test_longest_window_covers_entries_without_bars():
    assert features.longest_window(TECHNICAL) == 6  # macd: slow 4 + signal 2
    assert features.longest_window([{"name": "ma_ratio", "fast": 20, "slow": 50}]) == 50
    with pytest.raises(ValueError, match="longest feature window 6"):
        features.compute(_ohlcv(), {"min_history_bars": 5, "list": TECHNICAL})


def test_missing_bar_is_median_filled_across_tickers():
    closes = {"A": [10, 11, 12, 13], "B": [10, 10, 10, 11], "C": [10, 12, 12, None, 12]}
    out = features.compute(_prices(closes), {**CFG, "list": [{"name": "momentum", "bars": 1}]})
    day4 = out.filter(pl.col("timestamp").dt.day() == 4).sort("ticker")
    assert day4["ticker"].to_list() == ["A", "B", "C"]  # C keeps its node despite no bar
    assert day4["momentum_1"][2] == pytest.approx(np.median([13 / 12 - 1, 11 / 10 - 1]))


def test_late_listing_waits_for_its_own_history():
    out = features.compute(_prices({"A": [10] * 6, "B": [None, None, 10, 10, 10, 10]}), CFG)
    assert out.filter(pl.col("ticker") == "B")["timestamp"].dt.day().to_list() == [6]


def test_no_lookahead_truncating_the_future_changes_nothing():
    rng = np.random.default_rng(0)
    closes: dict[str, list[float | None]] = {
        t: [float(c) for c in 100 * np.cumprod(1 + rng.normal(0, 0.02, 40))] for t in "ABC"
    }
    closes["B"][20] = None
    prices = _prices(closes)
    cutoff = prices["timestamp"].sort()[25]
    extra = [
        {"name": "momentum", "bars": 5, "skip": 2},
        {"name": "high_distance", "bars": 5},
        {"name": "max_return", "bars": 5},
    ]
    cfg = {"min_history_bars": 5, "list": CFG["list"] + extra}
    full = features.compute(prices, cfg).filter(pl.col("timestamp") <= cutoff)
    truncated = features.compute(prices.filter(pl.col("timestamp") <= cutoff), cfg)
    assert_frame_equal(full, truncated)


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        ({**CFG, "list": [{"name": "momentun", "bars": 2}]}, "unknown features"),
        ({**CFG, "min_history_bars": 2}, "longest feature window"),
    ],
)
def test_bad_config_raises(cfg, message):
    with pytest.raises(ValueError, match=message):
        features.compute(_prices({"A": [10] * 5}), cfg)
