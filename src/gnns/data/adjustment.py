"""Adjust a membership universe's raw bars with CRSP's distribution factors.

Contract: docs/CONTRACTS.md ("prices.parquet"). `gnns build-data` calls `build`, which
reads the raw bars and universe table `gnns build-universe` wrote (the table gives each
bar's PERMNO on its date) and the cached CRSP extracts, and returns the prices unwritten.
Problems are listed by `gnns check-data` (`gnns.data.checks`), not here. Nothing here
touches the network.
"""

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from gnns.data import security_master, store, universe, wrds

log = logging.getLogger(__name__)
EXTRACTS = {
    "crsp_distributions": ["permno", "disexdt", "disdetailtype", "disfacshr"],
    "crsp_daily": ["permno", "dlycaldt", "dlyret", "dlyprc", "dlyprevprc"],
    "crsp_delistings": ["permno", "delistingdt", "delret"],
}
BAR_COLS = ["open", "high", "low", "close", "volume"]
EVENT_COLS = ["security_id", "date", "factor", "split_factor"]


@dataclass
class Built:
    prices: pl.DataFrame
    manifest: dict  # fields beyond built_at/git_sha
    summary: list[str] = field(default_factory=list)


def build(name: str, start: date, end: date, root: Path, config_dir: Path) -> Built:
    """A membership universe's prices; raises if `gnns build-universe` hasn't built its raw
    bars for this date range. Reads `switch_ratio` rows from the overrides file."""
    ex = load_extracts(root)
    dest = root / name / "raw_bars"
    if not (dest / "manifest.json").exists():
        raise FileNotFoundError(f"{dest} missing; run gnns build-universe first")
    lf, m = store.open(dest)
    if (m.get("start"), m.get("end")) != (str(start), str(end)):
        raise ValueError(
            f"{name}'s raw bars were built for {m.get('start')}..{m.get('end')}, not "
            f"{start}..{end}; run gnns build-universe"
        )
    raw = lf.collect().with_columns(date=pl.col("timestamp").dt.date())
    table, _ = universe.load(root, name)
    ratios = security_master.read_switch_ratios(config_dir / "universes" / universe.OVERRIDES)
    return assemble(raw, table, ex, m["tickers"], start, end, ratios)


def load_extracts(root: Path) -> dict[str, pl.DataFrame]:
    """The cached CRSP extracts the adjustment reads; raises if one lacks a column."""
    ex = {}
    for n, cols in EXTRACTS.items():
        df, _ = wrds.load(root, n)
        if missing := sorted(set(cols) - set(df.columns)):
            raise ValueError(f"WRDS extract {n} lacks {missing}; re-run gnns fetch-wrds")
        ex[n] = df
    return ex


def assemble(
    raw: pl.DataFrame,
    table: pl.DataFrame,
    ex: dict[str, pl.DataFrame],
    tickers: list[str],
    start: date,
    end: date,
    ratios: pl.DataFrame | None = None,
) -> Built:
    crsp_last = ex["crsp_daily"]["dlycaldt"].max()
    assert isinstance(crsp_last, date)
    ids = table.select("security_id", "permno", date=pl.col("timestamp").dt.date())
    links = permno_links(ids)
    dist, _, _ = crsp_events(ex["crsp_distributions"], ex["crsp_daily"], links)
    switches = switch_events(ids, raw, ex["crsp_delistings"], ratios)
    prices = adjust(raw, combine(dist, switches.select(dist.columns)))
    store.validate(prices, tickers, start, end)
    summary = [
        f"{len(tickers)} securities, {prices.height:,} bars, {dist.height:,} CRSP distribution "
        f"days and {switches.height} CRSP record switches applied (gnns check-data lists "
        "anything left over)",
    ]
    manifest = {
        "source": "massive unadjusted bars x crsp distribution factors",
        "crsp_last": str(crsp_last),
        "tickers": tickers,
    }
    return Built(prices, manifest, summary)


def permno_links(ids: pl.DataFrame) -> pl.DataFrame:
    """(security_id, permno, vf, vt): from the universe table's `(security_id, date,
    permno)`, the first and last date each security carries each PERMNO (a distribution on
    a day without a row, inside that span, still counts)."""
    return (
        ids.drop_nulls("permno")
        .group_by("security_id", "permno")
        .agg(vf=pl.col("date").min(), vt=pl.col("date").max())
    )


def crsp_events(
    dist: pl.DataFrame, daily: pl.DataFrame, links: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """One row per (security_id, date) on which CRSP distributions take effect:
    `factor`, CRSP's whole day `|price| / (|previous price| × (1 + total return))` (cash
    and stock dividends, splits, spinoffs and returns of capital alike, and several on one
    day together, counted once), and `split_factor`, the product of `1 / (1 + disfacshr)`
    over the day's distributions (the share part, for volume).

    A distribution counts if its ex-date falls inside the span the security is linked to
    the PERMNO (`permno_links`): one after the security's last day there is its ending,
    which the delisting return covers. It takes effect on the PERMNO's first CRSP day with
    a price on or after the ex-date, so an ex-date on a day without trading (a market
    closure, a halt) moves to the next trading day.

    Also returns the distributions with no priced CRSP day inside the span
    (`security_id, date` = ex-date) and every linked CRSP day whose factor isn't 1 with no
    distribution taking effect (`security_id, date, factor`), both for `gnns check-data`.
    """
    day = daily.select(
        permno=_permno("permno"),
        date="dlycaldt",
        factor=pl.col("dlyprc").abs() / (pl.col("dlyprevprc").abs() * (1 + pl.col("dlyret"))),
    )
    ok = pl.col("factor").is_finite() & (pl.col("factor") > 0)
    priced = day.filter(ok.fill_null(False)).select("permno", eff="date").sort("eff")
    shr = pl.col("disfacshr").fill_null(0.0)
    d = (
        dist.select(
            permno=_permno("permno"),
            ex="disexdt",
            split=pl.when(1 + shr > 0).then(1 / (1 + shr)).otherwise(1.0),
        )
        .join(links, on="permno")
        .filter(pl.col("ex").is_between("vf", "vt"))
        .sort("ex")
        .join_asof(
            priced,
            left_on="ex",
            right_on="eff",
            by="permno",
            strategy="forward",
            check_sortedness=False,
        )
    )
    good = pl.col("eff").is_not_null() & (pl.col("eff") <= pl.col("vt"))
    unpriced = d.filter(~good).select("security_id", date="ex").unique().sort("security_id", "date")
    events = (
        d.filter(good)
        .group_by("security_id", "permno", "eff")
        .agg(split_factor=pl.col("split").product())
        .join(day.rename({"date": "eff"}), on=["permno", "eff"])
        .select("security_id", date="eff", factor="factor", split_factor="split_factor")
    )
    stray = (
        day.join(links, on="permno")
        .filter(pl.col("date").is_between("vf", "vt") & (pl.col("factor") != 1).fill_null(False))
        .join(events.select("security_id", "date"), on=["security_id", "date"], how="anti")
        .select("security_id", "date", "factor")
        .sort("security_id", "date")
    )
    return combine(events), unpriced, stray


def switch_events(
    ids: pl.DataFrame,
    raw: pl.DataFrame,
    delistings: pl.DataFrame,
    ratios: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """A security whose CRSP record (PERMNO) changes, e.g. in a reorganization CRSP books
    as the old record's delisting: one event on its first bar after the old record's last
    linked day, with the factor that makes the return across the switch equal the old
    record's CRSP delisting return, `close[next] / (close[last] × (1 + delret))`, like a
    split. A reviewed `switch_ratio` (`security_id, date, ratio`: new shares per old share,
    `security_master.read_switch_ratios`) replaces that factor with `1 / ratio`. No event
    without either, or without a bar on both sides (`gnns check-data` lists every switch).
    Columns: `security_id, date, factor, split_factor` (1), plus `last` (the old record's
    last linked day), `old`, `new` (PERMNOs), `delret` and `ratio`."""
    linked = (
        ids.drop_nulls("permno")
        .sort("security_id", "date")
        .with_columns(new=pl.col("permno").shift(-1).over("security_id"))
        .filter(pl.col("new").is_not_null() & (pl.col("new") != pl.col("permno")))
        .select("security_id", last="date", old="permno", new="new")
    )
    dl = (
        delistings.select(old=_permno("permno"), dd="delistingdt", delret="delret")
        .sort("dd")
        .unique("old", keep="last")
        .drop("dd")
    )
    bars = raw.select("security_id", "date", "close").sort("date")
    out = (
        linked.sort("last")
        .join_asof(
            bars.rename({"date": "bar_last", "close": "c_last"}),
            left_on="last",
            right_on="bar_last",
            by="security_id",
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(after=pl.col("last") + timedelta(days=1))
        .sort("after")
        .join_asof(
            bars.rename({"close": "c_next"}),
            left_on="after",
            right_on="date",
            by="security_id",
            strategy="forward",
            check_sortedness=False,
        )
        .join(dl, on="old", how="left")
    )
    if ratios is None:
        ratios = pl.DataFrame(
            schema={"security_id": pl.String, "date": pl.Date, "ratio": pl.Float64}
        )
    out = out.join(ratios, on=["security_id", "date"], how="left").with_columns(
        factor=pl.when(pl.col("ratio").is_not_null())
        .then(1 / pl.col("ratio"))
        .otherwise(pl.col("c_next") / (pl.col("c_last") * (1 + pl.col("delret")))),
        split_factor=pl.lit(1.0),
    )
    ok = pl.col("factor").is_finite() & (pl.col("factor") > 0)
    return out.filter(ok.fill_null(False)).select(
        "security_id", "date", "factor", "split_factor", "last", "old", "new", "delret", "ratio"
    )


def combine(*events: pl.DataFrame) -> pl.DataFrame:
    """Event frames (`security_id, date, factor, split_factor`) as one row per day."""
    return (
        pl.concat(events)
        .group_by("security_id", "date")
        .agg(pl.col("factor").product(), pl.col("split_factor").product())
        .sort("security_id", "date")
    )


def _permno(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Int64).cast(pl.String)


def adjust(raw: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """Unadjusted bars × the product of every later event's factor (OHLC); volume ÷ the
    product of later split factors. Returns the prices.parquet columns, keyed by
    security_id in `ticker`."""
    suffix = (
        events.sort("security_id", "date", descending=[False, True])
        .with_columns(
            f=pl.col("factor").cum_prod().over("security_id"),
            s=pl.col("split_factor").cum_prod().over("security_id"),
            key=pl.col("date") - timedelta(days=1),
        )
        .select("security_id", "key", "f", "s")
        .sort("key")
    )
    out = (
        raw.sort("date")
        .join_asof(
            suffix,
            left_on="date",
            right_on="key",
            by="security_id",
            strategy="forward",
            check_sortedness=False,
        )
        .with_columns(f=pl.col("f").fill_null(1.0), s=pl.col("s").fill_null(1.0))
        .with_columns(
            *(pl.col(c) * pl.col("f") for c in ("open", "high", "low", "close")),
            volume=pl.col("volume") / pl.col("s"),
        )
    )
    return out.select("timestamp", pl.col("security_id").alias("ticker"), *BAR_COLS).sort(
        "timestamp", "ticker"
    )
