"""Data checks, run once after each raw build (`gnns check-data`).

The builds apply uniform rules and stop only on output that would be invalid. Everything a
person or an agent should look at is listed here instead, in one file,
`<data_root>/<universe>/checks.csv` (`check, security_id, first, last, detail`), rewritten
on every run. A reviewer handles each issue with a reviewed row: an identifier fix or
`switch_ratio` in `config/universes/overrides.csv`, or a row in
`config/universes/accepted.csv` (`check, security_id, first, last, note`) marking that one
issue looked at and fine, which drops it from later runs. Contract: docs/CONTRACTS.md
("Data checks").

Each check is one function of the built data and the cached WRDS extracts returning
`security_id, first, last, detail`; CHECKS lists them in the order they are reported.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from gnns.config import CONFIG_DIR, ROOT
from gnns.data import adjustment, membership, security_master, store, universe, universes
from gnns.data import wrds as wrds_cache

log = logging.getLogger(__name__)
COLUMNS = ["check", "security_id", "first", "last", "detail"]
PRICE_TOLERANCE = 0.001  # a Massive price (or adjusted return) this far off CRSP's is listed
MATCH_TOLERANCES = (0.001, 0.005, 0.02)  # the printed CRSP return match
STRAY = 1e-4  # a CRSP day factor this far from 1 without a distribution is listed
ENDING_TYPES = {"SECMRG", "SECEX", "SECMWM"}  # CRSP distribution types that usually end a stock
EXTRACTS = ["crsp_daily", "crsp_distributions", "crsp_delistings", "ds_constituents"]
ACCEPTED = "accepted.csv"  # in config/universes/: reviewed issues accepted as they are


@dataclass
class Data:
    """Everything the checks read, loaded once."""

    table: pl.DataFrame  # the universe table, with `date`
    raw: pl.DataFrame  # raw bars, with `date`
    raw_manifest: dict
    prices: pl.DataFrame  # adjusted prices, with `date`
    ex: dict[str, pl.DataFrame]
    start: date  # data.start: member checks start here
    horizon: int
    list_code: int
    axis: pl.Series  # every session with a bar


@dataclass
class Result:
    issues: pl.DataFrame  # open issues (COLUMNS)
    counts: pl.DataFrame  # check, open, accepted
    match: dict[str, float]  # CRSP return match on member sessions
    path: Path


def run(cfg: dict) -> Result:
    """Run every check on the configured membership universe and write its checks.csv."""
    root = ROOT / cfg["data_root"]
    names = [
        n for n in cfg["data"]["universes"] if universes.spec(n, CONFIG_DIR)["kind"] == "membership"
    ]
    if not names:
        raise ValueError("data.universes has no membership universe to check")
    name = names[0]
    data = load(root, name, cfg)
    found = pl.concat([fn(data).with_columns(check=pl.lit(n)) for n, _, fn in CHECKS])
    found = found.select(COLUMNS).sort("check", "security_id", "first")
    accepted = read_accepted(CONFIG_DIR / "universes" / ACCEPTED)
    issues, n_accepted = drop_accepted(found, accepted)
    counts = pl.DataFrame(
        {
            "check": [n for n, _, _ in CHECKS],
            "open": [issues.filter(pl.col("check") == n).height for n, _, _ in CHECKS],
            "accepted": [n_accepted.get(n, 0) for n, _, _ in CHECKS],
        }
    )
    path = root / name / "checks.csv"
    issues.write_csv(path)
    return Result(issues, counts, crsp_match(data), path)


def load(root: Path, name: str, cfg: dict) -> Data:
    table, _ = universe.load(root, name)
    lf, raw_manifest = store.open(root / name / "raw_bars")
    raw = lf.collect().with_columns(date=pl.col("timestamp").dt.date())
    prices = store.load(root, name, cfg["data"]["bar"]).collect()
    ex = {n: wrds_cache.load(root, n)[0] for n in EXTRACTS}
    if missing := {"dlyopen", "dlyclose"} - set(ex["crsp_daily"].columns):
        raise ValueError(f"WRDS extract crsp_daily lacks {sorted(missing)}; re-run gnns fetch-wrds")
    return Data(
        table=table.with_columns(date=pl.col("timestamp").dt.date()),
        raw=raw,
        raw_manifest=raw_manifest,
        prices=prices.with_columns(date=pl.col("timestamp").dt.date()),
        ex=ex,
        start=cfg["data"]["start"],
        horizon=cfg["horizon_bars"],
        list_code=universes.spec(name, CONFIG_DIR)["list_code"],
        axis=raw["date"].unique().sort(),
    )


def read_accepted(path: Path) -> pl.DataFrame:
    """The reviewed accepted issues (`check, security_id, first, last, note`): one row per
    issue a reviewer looked at and accepted as it is. Empty if the file is absent."""
    cols = {
        "check": pl.String,
        "security_id": pl.String,
        "first": pl.Date,
        "last": pl.Date,
        "note": pl.String,
    }
    if not path.exists():
        return pl.DataFrame(schema=cols)
    df = pl.read_csv(path, schema_overrides={c: pl.String for c in cols})
    if missing := sorted(set(cols) - set(df.columns)):
        raise ValueError(f"{path}: missing columns {missing}")
    if unknown := sorted(set(df["check"]) - {n for n, _, _ in CHECKS}):
        raise ValueError(f"{path}: unknown checks {unknown}")
    return df.select(
        "check",
        "security_id",
        pl.col("first").str.to_date(),
        pl.col("last").str.to_date(),
        "note",
    )


def drop_accepted(issues: pl.DataFrame, accepted: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Issues not covered by an accepted row (same check and security, issue dates inside
    the row's `first`..`last`), and the number dropped per check."""
    if accepted.is_empty():
        return issues, {}
    covered = (
        issues.with_row_index("_i")
        .join(
            accepted.select("check", "security_id", a_first="first", a_last="last"),
            on=["security_id", "check"],
        )
        .filter((pl.col("first") >= pl.col("a_first")) & (pl.col("last") <= pl.col("a_last")))
        .select("_i", "check")
        .unique()
    )
    n = dict(covered.group_by("check").len().iter_rows())
    kept = issues.with_row_index("_i").join(covered, on=["_i"], how="anti").drop("_i")
    return kept, n


# --- Helpers ------------------------------------------------------------------------------


def _runs(rows: pl.DataFrame, axis: pl.Series, detail: pl.Expr | str) -> pl.DataFrame:
    """Rows (`security_id, date` + detail inputs) grouped into runs of consecutive
    sessions: `security_id, first, last, detail` (`detail` from each run's first row, with
    the run's length)."""
    if rows.is_empty():
        return _empty()
    pos = pl.DataFrame({"date": axis}).with_columns(_i=pl.int_range(pl.len()))
    d = pl.lit(detail) if isinstance(detail, str) else detail
    return (
        rows.join(pos, on="date")
        .sort("security_id", "_i")
        .with_columns(
            _run=(pl.col("_i").diff().fill_null(1) != 1).cum_sum().over("security_id"),
            _detail=d,
        )
        .group_by("security_id", "_run")
        .agg(
            first=pl.col("date").min(),
            last=pl.col("date").max(),
            _n=pl.len(),
            _detail=pl.col("_detail").first(),
        )
        .select(
            "security_id",
            "first",
            "last",
            detail=pl.col("_detail") + pl.lit(" (") + pl.col("_n").cast(pl.String) + " sessions)",
        )
    )


def _days(rows: pl.DataFrame, detail: pl.Expr) -> pl.DataFrame:
    """One issue per row (`security_id, date`)."""
    return rows.select("security_id", first="date", last="date", detail=detail)


def _empty() -> pl.DataFrame:
    return pl.DataFrame(
        schema={"security_id": pl.String, "first": pl.Date, "last": pl.Date, "detail": pl.String}
    )


def _members(d: Data) -> pl.DataFrame:
    return d.table.filter(pl.col("member") & (pl.col("date") >= d.start))


def _permno(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Int64).cast(pl.String)


def _crsp_day(d: Data) -> pl.DataFrame:
    return d.ex["crsp_daily"].select(
        permno=_permno("permno"),
        date="dlycaldt",
        crsp_open=pl.col("dlyopen").abs(),
        crsp_close=pl.col("dlyclose").abs(),
        crsp_ret="dlyret",
    )


def _ends(d: Data) -> pl.DataFrame:
    """`universe.crsp_ends` from the table's PERMNO links."""
    sm = (
        d.table.drop_nulls("permno")
        .group_by("security_id", "permno")
        .agg(valid_from=pl.col("date").min())
        .select(
            "security_id",
            id_type=pl.lit("permno"),
            value="permno",
            valid_from="valid_from",
        )
    )
    crsp_last = d.ex["crsp_daily"]["dlycaldt"].max()
    assert isinstance(crsp_last, date)
    return universe.crsp_ends(sm, d.ex["crsp_delistings"], d.ex["crsp_daily"], crsp_last)


def _fmt(x: pl.Expr, digits: int = 4) -> pl.Expr:
    return x.round(digits).cast(pl.String).fill_null("none")


# --- Checks -------------------------------------------------------------------------------


def member_without_bar(d: Data) -> pl.DataFrame:
    rows = _members(d).join(
        d.raw.select("security_id", "date"), on=["security_id", "date"], how="anti"
    )
    detail = (
        pl.when(pl.col("ticker_massive").is_null())
        .then(pl.lit("member without a Massive symbol"))
        .otherwise(pl.lit("member, but Massive has no bar for ") + pl.col("ticker_massive"))
    )
    return _runs(rows, d.axis, detail)


def permno_gap(d: Data) -> pl.DataFrame:
    rows = _members(d).filter(pl.col("permno").is_null())
    return _runs(rows, d.axis, "member without a PERMNO (the CUSIP link to CRSP failed)")


def member_without_mktcap(d: Data) -> pl.DataFrame:
    rows = _members(d).filter(pl.col("mktcap").is_null())
    return _runs(rows, d.axis, "member without a CRSP market cap")


def crsp_link_without_data(d: Data) -> pl.DataFrame:
    rows = (
        _members(d)
        .drop_nulls("permno")
        .join(_crsp_day(d).select("permno", "date"), on=["permno", "date"], how="anti")
    )
    return _runs(
        rows, d.axis, pl.lit("member linked to PERMNO ") + pl.col("permno") + " with no CRSP row"
    )


def permno_switch(d: Data) -> pl.DataFrame:
    ids = d.table.select("security_id", "permno", "date")
    ratios = security_master.read_switch_ratios(CONFIG_DIR / "universes" / universe.OVERRIDES)
    applied = adjustment.switch_events(ids, d.raw, d.ex["crsp_delistings"], ratios)
    every = (
        ids.drop_nulls("permno")
        .sort("security_id", "date")
        .with_columns(new=pl.col("permno").shift(-1).over("security_id"))
        .filter(pl.col("new").is_not_null() & (pl.col("new") != pl.col("permno")))
        .select("security_id", last="date", old="permno", new="new")
    )
    out = every.join(
        applied.select("security_id", "last", "date", "factor", "delret", "ratio"),
        on=["security_id", "last"],
        how="left",
    )
    detail = (
        pl.lit("CRSP record ")
        + pl.col("old")
        + " -> "
        + pl.col("new")
        + pl.lit(" after ")
        + pl.col("last").cast(pl.String)
        + pl.when(pl.col("factor").is_null())
        .then(pl.lit(": no factor applied (no CRSP delisting return or no bar on a side)"))
        .when(pl.col("ratio").is_not_null())
        .then(
            pl.lit(": reviewed switch_ratio ")
            + _fmt(pl.col("ratio"))
            + pl.lit(" new shares per old")
        )
        .otherwise(
            pl.lit(": return across it set to the old record's delisting return ")
            + _fmt(pl.col("delret"))
            + pl.lit(", factor ")
            + _fmt(pl.col("factor"))
        )
    )
    return out.select("security_id", first="last", last=pl.coalesce("date", "last"), detail=detail)


def delisting_gap(d: Data) -> pl.DataFrame:
    """Delisted securities whose last Massive bar is more than one session before CRSP's
    last trading day (the final value bridges the gap; see universe.delistings)."""
    last_bar = d.raw.group_by("security_id").agg(last_bar=pl.col("date").max())
    pos = pl.DataFrame({"date": d.axis}).with_columns(i=pl.int_range(pl.len()))
    out = (
        _ends(d)
        .join(last_bar, on="security_id")
        .join(pos.rename({"date": "last_bar", "i": "i_bar"}), on="last_bar")
        .sort("last_day")
        .join_asof(
            pos.rename({"date": "day_on_axis", "i": "i_day"}),
            left_on="last_day",
            right_on="day_on_axis",
            strategy="backward",
        )
        .with_columns(gap=pl.col("i_day") - pl.col("i_bar"))
        .filter(pl.col("gap") > 1)
    )
    detail = (
        pl.lit("last Massive bar is ")
        + pl.col("gap").cast(pl.String)
        + pl.lit(" sessions before CRSP's last trading day ")
        + pl.col("last_day").cast(pl.String)
    )
    return out.select("security_id", first="last_bar", last="last_day", detail=detail)


def delisting_without_return(d: Data) -> pl.DataFrame:
    ends = _ends(d).filter(pl.col("delret").is_null() | pl.col("last_price").is_null())
    return ends.select(
        "security_id",
        first="last_day",
        last="last_day",
        detail=pl.lit(
            "CRSP delists it with no delisting return and no priced delisting record: "
            "no final value"
        ),
    )


def stopped_without_delisting(d: Data) -> pl.DataFrame:
    """Securities whose bars stop before the data ends, with no CRSP delisting, that were
    members in their last horizon_bars + 1 rows (their labels there are missing)."""
    tail = (
        d.table.sort("security_id", "date")
        .group_by("security_id")
        .agg(pl.col("member").tail(d.horizon + 1).any().alias("late_member"))
    )
    last_bar = d.raw.group_by("security_id").agg(last_bar=pl.col("date").max())
    out = (
        last_bar.filter(pl.col("last_bar") < d.axis.max())
        .join(_ends(d).select("security_id"), on="security_id", how="anti")
        .join(tail, on="security_id")
        .filter(pl.col("late_member") & (pl.col("last_bar") >= d.start))
    )
    return out.select(
        "security_id",
        first="last_bar",
        last="last_bar",
        detail=pl.lit("bars stop with no CRSP delisting while a member"),
    )


def _bar_vs_crsp(d: Data, col: str) -> pl.DataFrame:
    rows = (
        _members(d)
        .drop_nulls("permno")
        .select("security_id", "date", "permno")
        .join(d.raw.select("security_id", "date", col), on=["security_id", "date"])
        .join(_crsp_day(d), on=["permno", "date"])
        .with_columns(off=pl.col(col) / pl.col(f"crsp_{col}") - 1)
        .filter(pl.col("off").abs() > PRICE_TOLERANCE)
    )
    detail = (
        pl.lit(f"Massive {col} ")
        + _fmt(pl.col(col))
        + pl.lit(f" vs CRSP {col} ")
        + _fmt(pl.col(f"crsp_{col}"))
        + pl.lit(" (")
        + _fmt(pl.col("off") * 100, 1)
        + pl.lit("%)")
    )
    return _days(rows, detail)


def close_vs_crsp(d: Data) -> pl.DataFrame:
    return _bar_vs_crsp(d, "close")


def open_vs_crsp(d: Data) -> pl.DataFrame:
    return _bar_vs_crsp(d, "open")


def _returns(d: Data) -> pl.DataFrame:
    """Member sessions with our adjusted close-to-close return, CRSP's `dlyret`, and
    whether both days' Massive closes match CRSP's."""
    p = d.prices.select(security_id="ticker", date="date", close="close").sort(
        "security_id", "date"
    )
    ours = p.with_columns(
        ret=pl.col("close") / pl.col("close").shift(1).over("security_id") - 1,
        prev_date=pl.col("date").shift(1).over("security_id"),
    )
    axis_prev = pl.DataFrame({"date": d.axis, "axis_prev": d.axis.shift(1)})
    return (
        _members(d)
        .drop_nulls("permno")
        .select("security_id", "date", "permno")
        .join(ours, on=["security_id", "date"])
        .join(axis_prev, on="date")
        .filter(pl.col("prev_date") == pl.col("axis_prev"))  # a bar the session before too
        .join(_crsp_day(d).select("permno", "date", "crsp_ret"), on=["permno", "date"])
        .drop_nulls("crsp_ret")
        .with_columns(diff=(pl.col("ret") - pl.col("crsp_ret")).abs())
    )


def adjustment_vs_crsp(d: Data) -> pl.DataFrame:
    """Member sessions whose adjusted return is off CRSP's by more than PRICE_TOLERANCE
    while neither day's Massive close is (`close_vs_crsp` lists those): the adjustment,
    not a bar, is off."""
    bad_close = close_vs_crsp(d).select("security_id", date="first")
    pos = pl.DataFrame({"date": d.axis, "next": d.axis.shift(-1)})
    near_bad = pl.concat(
        [bad_close, bad_close.join(pos, on="date").select("security_id", date="next")]
    ).drop_nulls()
    rows = (
        _returns(d)
        .filter(pl.col("diff") > PRICE_TOLERANCE)
        .join(near_bad, on=["security_id", "date"], how="anti")
    )
    detail = (
        pl.lit("adjusted return ")
        + _fmt(pl.col("ret"))
        + pl.lit(" vs CRSP's ")
        + _fmt(pl.col("crsp_ret"))
    )
    return _days(rows, detail)


def distribution_unapplied(d: Data) -> pl.DataFrame:
    _, unpriced, _ = adjustment.crsp_events(
        d.ex["crsp_distributions"], d.ex["crsp_daily"], _links(d)
    )
    return _days(
        unpriced,
        pl.lit("CRSP distribution with no priced CRSP day inside the link span: not applied"),
    )


def factor_without_distribution(d: Data) -> pl.DataFrame:
    _, _, stray = adjustment.crsp_events(d.ex["crsp_distributions"], d.ex["crsp_daily"], _links(d))
    rows = stray.filter((pl.col("factor") - 1).abs() > STRAY)
    return _days(
        rows,
        pl.lit("CRSP day factor ")
        + _fmt(pl.col("factor"), 6)
        + " with no distribution: not applied",
    )


def ending_type_distribution(d: Data) -> pl.DataFrame:
    """Distributions of a type that usually ends a stock (a merger or exchange), applied
    as an ordinary distribution because the stock still trades under that PERMNO."""
    rows = (
        d.ex["crsp_distributions"]
        .filter(pl.col("disdetailtype").is_in(list(ENDING_TYPES)))
        .select(permno=_permno("permno"), date="disexdt", type="disdetailtype")
        .join(_links(d), on="permno")
        .filter(pl.col("date").is_between("vf", "vt"))
    )
    return _days(
        rows,
        pl.lit("CRSP distribution typed ")
        + pl.col("type")
        + " applied while the stock still trades",
    )


def invalid_bars_dropped(d: Data) -> pl.DataFrame:
    rows = [r.split(" ") for r in d.raw_manifest.get("invalid_bars_dropped", [])]
    if not rows:
        return _empty()
    df = pl.DataFrame(rows, schema=["security_id", "date"], orient="row").with_columns(
        pl.col("date").str.to_date()
    )
    return _days(df, pl.lit("Massive bar breaks the OHLC invariants: dropped"))


def list_entry_not_in_universe(d: Data) -> pl.DataFrame:
    """S&P list entries whose security isn't in the universe table (a placeholder line,
    or a security the build couldn't identify)."""
    end = d.axis.max()
    assert isinstance(end, date)
    lists = membership.list_members(d.ex["ds_constituents"], d.list_code, d.start, end)
    rows = lists.join(d.table.select("security_id").unique(), on="security_id", how="anti")
    return rows.group_by("security_id").agg(
        first=pl.col("list_date").min(),
        last=pl.col("list_date").max(),
        detail=pl.lit("on the S&P list but not in the universe table (")
        + pl.len().cast(pl.String)
        + " lists)",
    )


def _links(d: Data) -> pl.DataFrame:
    return adjustment.permno_links(d.table.select("security_id", "permno", "date"))


def crsp_match(d: Data) -> dict[str, float]:
    """How often our adjusted close-to-close return matches CRSP's `dlyret` on member
    sessions from data.start (with a bar the session before too)."""
    r = _returns(d)
    shares = {
        f"within_{t}": r.select((pl.col("diff") <= t).mean()).item() for t in MATCH_TOLERANCES
    }
    shares["compared"] = float(r.height)
    return shares


CHECKS: list[tuple[str, str, Callable[[Data], pl.DataFrame]]] = [
    (
        "member_without_bar",
        "member sessions with no Massive bar (halts, missing symbols)",
        member_without_bar,
    ),
    ("permno_gap", "member sessions with no PERMNO after the one-session bridge", permno_gap),
    (
        "member_without_mktcap",
        "member sessions with no market cap after the carry",
        member_without_mktcap,
    ),
    (
        "crsp_link_without_data",
        "member sessions linked to a PERMNO CRSP has no row for",
        crsp_link_without_data,
    ),
    (
        "permno_switch",
        "every CRSP record switch inside one security (check the factor)",
        permno_switch,
    ),
    (
        "delisting_gap",
        "last Massive bar more than one session before CRSP's last day",
        delisting_gap,
    ),
    ("delisting_without_return", "CRSP delistings with no final value", delisting_without_return),
    (
        "stopped_without_delisting",
        "members whose bars stop with no CRSP delisting",
        stopped_without_delisting,
    ),
    ("close_vs_crsp", "member sessions whose Massive close is off CRSP's", close_vs_crsp),
    ("open_vs_crsp", "member sessions whose Massive open is off CRSP's", open_vs_crsp),
    (
        "adjustment_vs_crsp",
        "adjusted returns off CRSP's where the closes match",
        adjustment_vs_crsp,
    ),
    ("distribution_unapplied", "CRSP distributions not applied", distribution_unapplied),
    (
        "factor_without_distribution",
        "CRSP day factors not 1 with no distribution",
        factor_without_distribution,
    ),
    (
        "ending_type_distribution",
        "merger/exchange-type distributions applied",
        ending_type_distribution,
    ),
    ("invalid_bars_dropped", "Massive bars dropped as invalid", invalid_bars_dropped),
    (
        "list_entry_not_in_universe",
        "S&P list entries missing from the table",
        list_entry_not_in_universe,
    ),
]
