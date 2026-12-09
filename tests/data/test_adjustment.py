"""Price adjustment with CRSP's distribution factors and record switches."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from gnns.data import adjustment

NY = ZoneInfo("America/New_York")
CRSP_LAST = date(2025, 12, 31)
LINKS = pl.DataFrame(
    {"security_id": ["1"], "permno": ["10"], "vf": [date(2000, 1, 1)], "vt": [date(2030, 1, 1)]}
)


def _days(start: date, n: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


def _dist(rows) -> pl.DataFrame:
    """(permno, ex-date, detail type, disfacshr)."""
    return pl.DataFrame(
        rows,
        schema={
            "permno": pl.Int64,
            "disexdt": pl.Date,
            "disdetailtype": pl.String,
            "disfacshr": pl.Float64,
        },
        orient="row",
    )


def _daily(rows) -> pl.DataFrame:
    """(permno, date, ret, price, previous price)."""
    return pl.DataFrame(
        rows,
        schema={
            "permno": pl.Int64,
            "dlycaldt": pl.Date,
            "dlyret": pl.Float64,
            "dlyprc": pl.Float64,
            "dlyprevprc": pl.Float64,
        },
        orient="row",
    )


def test_one_crsp_factor_per_distribution_day_covers_every_kind():
    d = _days(date(2020, 1, 1), 6)
    dist = _dist(
        [
            (10, d[1], "CASHD", 0.0),  # $1 cash dividend: 100 -> 99, return 0
            (10, d[2], "SPLIT", 1.0),  # 2-for-1: 99 -> 49.5, return 0
            (10, d[3], "SECSO", 0.0),  # spinoff: 49.5 -> 42, holder return +1%
            # A merger/exchange type while the stock still trades: an ordinary distribution.
            (10, d[4], "SECEX", 0.0),
        ]
    )
    daily = _daily(
        [
            (10, d[0], 0.0, 100.0, 100.0),
            (10, d[1], 0.0, 99.0, 100.0),
            (10, d[2], 0.0, 49.5, 99.0),
            (10, d[3], 0.01, 42.0, 49.5),
            (10, d[4], 0.0, 40.0, 42.0),
            (10, d[5], 0.0, -21.0, 20.0),  # off 1 with no distribution: listed only
        ]
    )
    ev, unpriced, stray = adjustment.crsp_events(dist, daily, LINKS)
    assert ev.select("date", "factor", "split_factor").rows() == [
        (d[1], pytest.approx(0.99), pytest.approx(1.0)),
        (d[2], pytest.approx(0.5), pytest.approx(0.5)),
        (d[3], pytest.approx(42.0 / (49.5 * 1.01)), pytest.approx(1.0)),
        (d[4], pytest.approx(40.0 / 42.0), pytest.approx(1.0)),
    ]
    assert unpriced.is_empty()
    assert stray.select("security_id", "date").rows() == [("1", d[5])]


def test_an_ex_date_without_trading_takes_effect_on_the_next_crsp_trading_day():
    d = _days(date(2012, 10, 26), 6)  # 10-29 and 10-30: the market is closed (Sandy)
    dist = _dist([(10, d[3], "CDIV", 0.0), (10, d[3], "CDIV", 0.0)])  # two on one day
    daily = _daily(
        [
            (10, d[0], 0.0, 50.0, 50.0),
            (10, d[5], 0.0, 48.0, 50.0),  # 10-31: the two $1 dividends, return 0
        ]
    )
    ev, unpriced, stray = adjustment.crsp_events(dist, daily, LINKS)
    # One event on 10-31, CRSP's whole-day factor counted once.
    assert ev.select("date", "factor").rows() == [(d[5], pytest.approx(48.0 / 50.0))]
    assert unpriced.is_empty() and stray.is_empty()


def test_a_distribution_after_the_link_span_ends_the_stock_and_is_not_applied():
    d = _days(date(2020, 1, 1), 3)
    links = LINKS.with_columns(vt=pl.lit(d[1]))
    dist = _dist([(10, d[2], "SECMRG", 0.0)])  # the merger pays out after the last day
    daily = _daily([(10, d[1], 0.0, 30.0, 30.0), (10, d[2], 0.0, 0.0, 30.0)])
    ev, unpriced, _ = adjustment.crsp_events(dist, daily, links)
    assert ev.is_empty() and unpriced.is_empty()


def test_a_crsp_record_switch_makes_the_return_across_it_the_old_records_delisting_return():
    d = _days(date(2021, 6, 1), 4)
    ids = pl.DataFrame({"security_id": ["1"] * 4, "date": d, "permno": ["10", "10", "11", "11"]})
    # Each old share became 2 new shares (price 100 -> 52): CRSP's delisting return +4%.
    raw = _raw([(d[0], 100.0, 1.0), (d[1], 100.0, 1.0), (d[2], 52.0, 1.0), (d[3], 53.0, 1.0)])
    delistings = pl.DataFrame(
        {"permno": [10], "delistingdt": [d[1]], "delret": [0.04]},
        schema={"permno": pl.Int64, "delistingdt": pl.Date, "delret": pl.Float64},
    )
    sw = adjustment.switch_events(ids, raw, delistings)
    assert sw.select("date", "old", "new").rows() == [(d[2], "10", "11")]
    out = adjustment.adjust(
        raw, adjustment.combine(sw.select("security_id", "date", "factor", "split_factor"))
    )
    c = out["close"].to_list()
    assert c[2] / c[1] - 1 == pytest.approx(0.04)
    assert c[3] / c[2] - 1 == pytest.approx(53 / 52 - 1)
    # A reviewed ratio (2 new shares per old) replaces CRSP's delisting return.
    ratios = pl.DataFrame({"security_id": ["1"], "date": [d[2]], "ratio": [2.0]})
    sw = adjustment.switch_events(ids, raw, delistings, ratios)
    assert sw["factor"].to_list() == [pytest.approx(0.5)]
    out = adjustment.adjust(raw, adjustment.combine(sw.select(*adjustment.EVENT_COLS)))
    c = out["close"].to_list()
    assert c[2] / c[1] - 1 == pytest.approx(2 * 52 / 100 - 1)


def test_a_distribution_without_a_crsp_day_row_is_reported():
    d = date(2020, 1, 2)
    ev, unpriced, _ = adjustment.crsp_events(_dist([(10, d, "CASHD", 0.0)]), _daily([]), LINKS)
    assert ev.is_empty() and unpriced.rows() == [("1", d)]


def _raw(rows) -> pl.DataFrame:
    """(date, close, volume) of security 1, open = high = low = close."""
    return pl.DataFrame(
        [
            ("1", d, datetime(d.year, d.month, d.day, 16, tzinfo=NY), c, c, c, c, v)
            for d, c, v in rows
        ],
        schema={
            "security_id": pl.String,
            "date": pl.Date,
            "timestamp": pl.Datetime("us", "America/New_York"),
            **dict.fromkeys(adjustment.BAR_COLS, pl.Float64),
        },
        orient="row",
    )


def test_adjust_reproduces_total_returns_across_a_split_and_a_dividend():
    d = _days(date(2020, 1, 1), 4)
    # 2:1 split on d1 (100 -> 50), $1 dividend on d3 (ex-date close drops 51 -> 50).
    raw = _raw([(d[0], 100.0, 10.0), (d[1], 50.0, 20.0), (d[2], 51.0, 20.0), (d[3], 50.0, 20.0)])
    events = pl.DataFrame(
        {
            "security_id": ["1", "1"],
            "date": [d[1], d[3]],
            "factor": [0.5, 1 - 1 / 51],
            "split_factor": [0.5, 1.0],
        }
    )
    out = adjustment.adjust(raw, events)
    c = out["close"].to_list()
    assert c[3] == pytest.approx(50.0)  # the latest bar is unadjusted
    assert c[1] / c[0] - 1 == pytest.approx(0.0)  # the split is not a return
    assert c[3] / c[2] - 1 == pytest.approx(50 / 51 / (1 - 1 / 51) - 1)  # total return 0
    assert out["volume"].to_list() == pytest.approx([20.0, 20.0, 20.0, 20.0])
    assert out.columns == ["timestamp", "ticker", *adjustment.BAR_COLS]


def _prices(rows) -> pl.DataFrame:
    return pl.DataFrame(
        [(datetime(d.year, d.month, d.day, 16, tzinfo=NY), t, c) for t, d, c in rows],
        schema={
            "timestamp": pl.Datetime("us", "America/New_York"),
            "ticker": pl.String,
            "close": pl.Float64,
        },
        orient="row",
    )


def test_permno_links_span_each_permnos_dates():
    ids = pl.DataFrame(
        {
            "security_id": ["1", "1", "1", "1"],
            "date": _days(date(2020, 1, 1), 4),
            "permno": ["10", "10", None, "11"],
        }
    )
    links = adjustment.permno_links(ids).sort("permno")
    assert links.rows() == [
        ("1", "10", date(2020, 1, 1), date(2020, 1, 2)),
        ("1", "11", date(2020, 1, 4), date(2020, 1, 4)),
    ]


def test_build_needs_the_universe_build_first(tmp_path, monkeypatch):
    from gnns.data import wrds

    monkeypatch.setattr(
        wrds,
        "load",
        lambda root, name: (
            pl.DataFrame({c: [] for c in adjustment.EXTRACTS[name]}),
            {},
        ),
    )
    with pytest.raises(FileNotFoundError, match="run gnns build-universe first"):
        adjustment.build("u", date(2020, 1, 1), date(2020, 12, 31), tmp_path, tmp_path)
