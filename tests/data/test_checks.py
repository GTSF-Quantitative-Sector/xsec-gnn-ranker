"""gnns check-data: each check on a small fixture, and accepted overrides rows."""

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from gnns.data import checks, security_master

NY = ZoneInfo("America/New_York")
D = [date(2024, 3, 4) + timedelta(days=i) for i in range(5)]


def _ts(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, 16, tzinfo=NY)


def _data(
    *,
    members: dict[str, list[date]],
    bars: list[tuple[str, date, float, float]],
    crsp: Sequence[tuple[int, date, float, float, float | None]],
    prices: list[tuple[str, date, float]] | None = None,
    permno: dict[str, str] | None = None,
) -> checks.Data:
    """Members per security (all with PERMNO `permno[sid]`, default '1'), raw bars (sid,
    date, open, close), CRSP rows (permno, date, open, close, ret)."""
    permno = permno or {}
    rows = sorted(
        {(s, d) for s, d, _, _ in bars} | {(s, d) for s, ds in members.items() for d in ds}
    )
    table = pl.DataFrame(
        {
            "timestamp": [_ts(d) for _, d in rows],
            "security_id": [s for s, _ in rows],
            "member": [d in members.get(s, []) for s, d in rows],
            "ticker_massive": [f"T{s}" for s, _ in rows],
            "permno": [permno.get(s, "1") for s, _ in rows],
            "mktcap": [1.0] * len(rows),
        }
    ).with_columns(date=pl.col("timestamp").dt.date())
    raw = pl.DataFrame(bars, schema=["security_id", "date", "open", "close"], orient="row")
    p = prices or [(s, d, c) for s, d, _, c in bars]
    daily = pl.DataFrame(
        crsp,
        schema={
            "permno": pl.Int64,
            "dlycaldt": pl.Date,
            "dlyopen": pl.Float64,
            "dlyclose": pl.Float64,
            "dlyret": pl.Float64,
        },
        orient="row",
    )
    return checks.Data(
        table=table,
        raw=raw,
        raw_manifest={},
        prices=pl.DataFrame(p, schema=["ticker", "date", "close"], orient="row"),
        ex={"crsp_daily": daily},
        start=D[0],
        horizon=5,
        list_code=4408,
        axis=pl.Series("date", D),
    )


def test_a_massive_close_or_open_off_crsps_is_listed():
    d = _data(
        members={"A": D[:2]},
        bars=[("A", D[0], 10.0, 10.0), ("A", D[1], 10.0, 11.0)],
        crsp=[(1, D[0], 10.0, 10.0, 0.0), (1, D[1], 10.5, 10.0, 0.0)],
    )
    close = checks.close_vs_crsp(d)
    assert close.select("security_id", "first").rows() == [("A", D[1])]
    assert "Massive close 11.0 vs CRSP close 10.0" in close["detail"][0]
    assert checks.open_vs_crsp(d).select("first").rows() == [(D[1],)]


def test_a_return_mismatch_explained_by_a_bad_close_is_not_an_adjustment_issue():
    # A's close on D1 is off CRSP's (11 vs 10), so D1 and D2's returns are off too: one
    # close_vs_crsp issue, no adjustment_vs_crsp issue. B's closes match CRSP but its
    # adjusted price misses a factor on D1: an adjustment issue.
    bars = [("A", D[0], 10.0, 10.0), ("A", D[1], 10.0, 11.0), ("A", D[2], 10.0, 10.0)]
    bars += [("B", D[0], 20.0, 20.0), ("B", D[1], 20.0, 19.0), ("B", D[2], 19.0, 19.0)]
    d = _data(
        members={"A": D[:3], "B": D[:3]},
        bars=bars,
        crsp=[(1, x, 10.0, 10.0, 0.0) for x in D[:3]]
        + [(2, D[0], 20.0, 20.0, 0.0), (2, D[1], 19.0, 19.0, 0.0), (2, D[2], 19.0, 19.0, 0.0)],
        prices=[(s, x, c) for s, x, _, c in bars],
        permno={"B": "2"},
    )
    adj = checks.adjustment_vs_crsp(d)
    assert adj.select("security_id", "first").rows() == [("B", D[1])]
    assert checks.close_vs_crsp(d)["security_id"].to_list() == ["A"]
    m = checks.crsp_match(d)
    assert m["compared"] == 4.0


def test_member_sessions_without_a_bar_are_listed_as_runs():
    d = _data(
        members={"A": D},
        bars=[("A", D[0], 1.0, 1.0), ("A", D[3], 1.0, 1.0), ("A", D[4], 1.0, 1.0)],
        crsp=[],
    )
    out = checks.member_without_bar(d)
    assert out.select("security_id", "first", "last").rows() == [("A", D[1], D[2])]
    assert out["detail"][0] == "member, but Massive has no bar for TA (2 sessions)"


def test_accepted_rows_drop_the_issues_they_cover():
    issues = pl.DataFrame(
        {
            "check": ["close_vs_crsp", "close_vs_crsp", "permno_gap"],
            "security_id": ["A", "A", "A"],
            "first": [D[1], D[3], D[1]],
            "last": [D[1], D[3], D[1]],
            "detail": ["x", "y", "z"],
        }
    )
    accepted = pl.DataFrame(
        {
            "check": ["close_vs_crsp"],
            "security_id": ["A"],
            "first": [D[0]],
            "last": [D[2]],
            "note": ["reviewed"],
        }
    )
    kept, n = checks.drop_accepted(issues, accepted)
    assert kept["detail"].to_list() == ["y", "z"]  # D3 is outside the accepted dates
    assert n == {"close_vs_crsp": 1}


def test_accepted_issues_live_in_their_own_file_and_name_real_checks(tmp_path):
    path = tmp_path / "accepted.csv"
    path.write_text(
        "check,security_id,first,last,note\n"
        "close_vs_crsp,1,2020-01-02,2020-01-02,a late Massive print (reviewed)\n"
    )
    assert checks.read_accepted(path).select("check", "security_id", "first").rows() == [
        ("close_vs_crsp", "1", date(2020, 1, 2))
    ]
    path.write_text("check,security_id,first,last,note\nno_such_check,1,2020-01-02,2020-01-02,x\n")
    with pytest.raises(ValueError, match="unknown checks"):
        checks.read_accepted(path)


def test_switch_ratio_rows_never_reach_the_identifier_table(tmp_path):
    path = tmp_path / "overrides.csv"
    path.write_text(
        "security_id,id_type,value,valid_from,valid_to,note\n"
        "1,ticker_massive,AAA,2020-01-01,2020-02-01,a fix\n"
        "1,switch_ratio,2.0,2020-03-02,2020-03-02,two new shares per old\n"
    )
    assert security_master.read_overrides(path)["id_type"].to_list() == ["ticker_massive"]
    assert security_master.read_switch_ratios(path).rows() == [("1", date(2020, 3, 2), 2.0)]


def test_every_check_is_listed_once():
    names = [n for n, _, _ in checks.CHECKS]
    assert len(names) == len(set(names))
    with pytest.raises(StopIteration):
        next(n for n in names if " " in n)
