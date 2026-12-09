from datetime import datetime, timedelta

import polars as pl
import pytest

from gnns.data.labels import forward_returns

T0 = datetime(2024, 1, 1, 16)


def _prices(opens: dict[str, list[float | None]]) -> pl.DataFrame:
    """Bars from per-ticker open lists (close = open * 2, to catch close misuse)."""
    rows = [
        (T0 + timedelta(days=i), ticker, o, o * 2)
        for ticker, os in opens.items()
        for i, o in enumerate(os)
        if o is not None
    ]
    return pl.DataFrame(rows, schema=["timestamp", "ticker", "open", "close"], orient="row")


def test_next_open_to_open_h_bars_later():
    out = forward_returns(_prices({"A": [10, 11, 12, 15, 9, 8]}), horizon_bars=2)
    # t=day0: open[1]=11 -> open[3]=15; t=day1: 12 -> 9; t=day2: 15 -> 8; later t have no exit.
    assert out["fwd_return"].to_list() == pytest.approx([15 / 11 - 1, 9 / 12 - 1, 8 / 15 - 1])
    assert out["label_end"].to_list() == [T0 + timedelta(days=d) for d in (3, 4, 5)]


def test_a_missing_entry_bar_enters_at_the_first_open_inside_the_window():
    out = forward_returns(_prices({"A": [10, 11, 12, 13, 14], "B": [10, None, 12, 13, 14]}), 2)
    b = out.filter(pl.col("ticker") == "B")
    # B has no bar 1 (an all-day halt): day 0 buys at the next open, open[2]=12, and still
    # sells at open[3]=13, so the label ends at bar 3 as usual.
    assert b["fwd_return"].to_list()[0] == pytest.approx(13 / 12 - 1)
    assert b["label_end"][0] == T0 + timedelta(days=3)


def test_no_open_before_the_exit_bar_gives_no_label():
    # Horizon 1: the window is bar i+1 alone, so B's day 0 has nothing to buy at.
    out = forward_returns(_prices({"A": [10, 11, 12, 13, 14], "B": [10, None, 12, 13, 14]}), 1)
    bars = (pl.col("timestamp") - T0).dt.total_days()
    b = out.filter(pl.col("ticker") == "B").select(bars)["timestamp"].to_list()
    assert b == [1, 2]
    assert out.filter(pl.col("ticker") == "A").height == 3


def test_the_entry_rule_never_reads_a_bar_after_the_exit():
    a_bars: list[float | None] = [10, 11, 12, 13, 14, 15]
    base: dict[str, list[float | None]] = {"A": a_bars, "B": [10, None, None, 13, 99, 15]}
    later: dict[str, list[float | None]] = {"A": a_bars, "B": [10, None, None, 13, 50, 15]}
    a, b = forward_returns(_prices(base), 2), forward_returns(_prices(later), 2)
    first = pl.col("ticker") == "B"
    # Day 0's window is bars 1..2, both missing: no label, whatever comes after the exit.
    day1 = T0 + timedelta(days=1)
    assert a.filter(first)["timestamp"].min() == b.filter(first)["timestamp"].min() == day1


FULL: list[float | None] = [1.0] * 6  # B trades every day, so day 3 is on the bar axis


def test_a_missing_exit_bar_of_a_still_trading_ticker_exits_at_the_last_close():
    # A has no bar 3 (a no-trade day or a halt) but trades again at bar 4.
    out = forward_returns(_prices({"A": [10, 11, 12, None, 14, 15], "B": FULL}), 2)
    a = out.filter(pl.col("ticker") == "A")
    # t=day0: enter open[1]=11; exit bar 3 is missing -> the last close before it, close[2]=24.
    # t=day1: 12 -> open[4]=14. t=day2: no bar 3, so it buys at open[4]=14 -> open[5]=15.
    assert a["fwd_return"].to_list() == pytest.approx([24 / 11 - 1, 14 / 12 - 1, 15 / 14 - 1])
    # The label is still known at bar 3's time.
    assert a["label_end"][0] == T0 + timedelta(days=3)


def test_the_last_close_rule_never_reads_a_bar_after_the_exit():
    base: dict[str, list[float | None]] = {"A": [10, 11, 12, None, 14, 15], "B": FULL}
    later: dict[str, list[float | None]] = {"A": [10, 11, 12, None, 99, 15], "B": FULL}
    a, b = forward_returns(_prices(base), 2), forward_returns(_prices(later), 2)
    assert a["fwd_return"][0] == pytest.approx(b["fwd_return"][0])  # A at day 0


def test_label_ignores_bar_t_itself():
    base: dict[str, list[float | None]] = {"A": [10.0, 11.0, 12.0, 13.0]}
    changed: dict[str, list[float | None]] = {"A": [99.0, 11.0, 12.0, 13.0]}  # only bar 0
    a, b = forward_returns(_prices(base), 1), forward_returns(_prices(changed), 1)
    assert a.filter(pl.col("timestamp") == T0)["fwd_return"].item() == pytest.approx(
        b.filter(pl.col("timestamp") == T0)["fwd_return"].item()
    )


def _delist(ticker: str, day: int, delret: float) -> pl.DataFrame:
    return pl.DataFrame(
        {"ticker": [ticker], "last_bar": [T0 + timedelta(days=day)], "delret": [delret]}
    )


def test_a_delisting_inside_the_window_labels_from_the_final_value():
    # #3's repro: X trades days 0-3 of a 10-day axis; horizon 5 -> day 0 exits on day 6.
    prices = _prices({"A": [10.0 + i for i in range(10)], "X": [4.0, 4.0, 4.0, 5.0]})
    plain = forward_returns(prices, 5)
    assert plain.filter(pl.col("ticker") == "X").is_empty()
    out = forward_returns(prices, 5, _delist("X", 3, -0.5)).filter(pl.col("ticker") == "X")
    bars = (pl.col("timestamp") - T0).dt.total_days()
    # Final value = close[3] * (1 + delret) = 10 * 0.5 = 5. Days 0-2 enter at open[t+1] = 4
    # (day 2 enters at day 3's open, 5); day 3 is the last bar, so its label is delret.
    assert out.select(bars)["timestamp"].to_list() == [0, 1, 2, 3]
    assert out["fwd_return"].to_list() == pytest.approx([5 / 4 - 1, 5 / 4 - 1, 5 / 5 - 1, -0.5])
    assert out["label_end"].to_list() == [T0 + timedelta(days=d) for d in (6, 7, 8, 9)]


def test_delisting_labels_respect_the_trailing_cutoff_and_leave_others_alone():
    prices = _prices({"A": [10.0 + i for i in range(10)], "X": [4.0] * 8})
    out = forward_returns(prices, 5, _delist("X", 7, 0.0))
    # Positions with i + 1 + 5 > 9 (days 4..9) have no label, delisted or not.
    assert out["timestamp"].max() == T0 + timedelta(days=3)
    a_plain = forward_returns(prices, 5).filter(pl.col("ticker") == "A")
    assert out.filter(pl.col("ticker") == "A").equals(a_plain)


def test_a_missing_bar_without_a_delisting_stays_missing():
    prices = _prices({"A": [10.0 + i for i in range(10)], "X": [4.0, 4.0, 4.0, 5.0]})
    out = forward_returns(prices, 5, _delist("A", 9, 0.0))
    assert out.filter(pl.col("ticker") == "X").is_empty()
