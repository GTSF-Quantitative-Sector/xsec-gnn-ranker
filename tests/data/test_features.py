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
