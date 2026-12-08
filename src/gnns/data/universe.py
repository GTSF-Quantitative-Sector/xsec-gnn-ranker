"""Build a membership universe (the central `sp500`): the universe table, the raw bars its
prices are adjusted from, and the delistings.

Contract: docs/CONTRACTS.md ("Membership universes", "Identifiers"). `gnns
build-universe` calls `build`: `fetch_bars` (Massive, the only network step), then
`assemble`, a pure function of the cached WRDS extracts and the bars (tested on fixtures).
The universe table holds every session each security trades, with `member` marking S&P
membership; restrictions (`gnns.data.restrict`) narrow the members to a construction's
tradeable set. The dated identifier
table (`gnns.data.security_master`) is built, corrected by `config/universes/overrides.csv`
and checked here, in memory; the table's and raw bars' identifier columns come from it.
"""

import logging
import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from gnns.data import massive, membership, restrict, security_master, store, universes, wrds
from gnns.data.security_master import FAR

log = logging.getLogger(__name__)
TZ = "America/New_York"
# Extract -> columns this build reads (an older cache lacks some: re-run gnns fetch-wrds).
EXTRACTS = {
    "ds_constituents": ["indexlistintcode", "infocode", "startdate", "enddate"],
    "ds_tickers": ["infocode", "startdate", "enddate", "ticker"],
    "ds_cusips": ["infocode", "startdate", "enddate", "cusip"],
    "ds_names": ["infocode", "startdate", "enddate", "dscmpycode", "isin", "dsqtname"],
    "crsp_security": ["permno", "permco", "secinfostartdt", "secinfoenddt", "cusip", "ticker"],
    "crsp_delistings": ["permno", "delistingdt", "delret"],
    "crsp_daily": ["permno", "permco", "dlycaldt", "dlyprc", "dlycap", "dlydelflg"],
    # dlyopen/dlyclose are read by gnns check-data (gnns.data.checks), not by this build.
}
FETCH_PAD_DAYS = 10  # extra days of bars around each symbol's window
BOUNDARY_DAYS = 7  # around a ticker change, the neighbouring symbol may carry the bars
MAX_SEAM = 0.2  # a borrowed symbol's close must be within this |log move| of the last close
WORKERS = 8
CLASS_MARK = re.compile(r"'[A-Z]'")  # Datastream marks share classes like ALPHABET 'A'
BAR_COLS = ["open", "high", "low", "close", "volume", "vwap"]
ID_COLUMNS = (
    "ticker_massive",
    "ticker_datastream",
    "ticker_crsp",
    "cusip",
    "isin",
    "company",
    "permno",
    "permco",
)
CAP_UNIT = 1000.0  # CRSP's dlycap is in thousands of dollars
DEFAULT_ADV_WINDOWS = universes.DEFAULT_ADV_WINDOWS
OVERRIDES = "overrides.csv"  # reviewed identifier fixes, in config/universes/


@dataclass
class Built:
    """Everything a membership universe's build produces, unwritten."""

    universe: pl.DataFrame
    raw_bars: pl.DataFrame
    delistings: pl.DataFrame
    manifests: dict[str, dict]  # dataset -> manifest fields beyond built_at/git_sha
    summary: list[str] = field(default_factory=list)


def schema(adv_windows: tuple[int, ...] | list[int] = DEFAULT_ADV_WINDOWS) -> dict:
    """The universe table's columns (`universe.parquet`, docs/CONTRACTS.md)."""
    return {
        "timestamp": pl.Datetime("us", TZ),
        "security_id": pl.String,
        "list_date": pl.Date,
        "member": pl.Boolean,
        **dict.fromkeys(ID_COLUMNS, pl.String),
        "dollar_volume": pl.Float64,
        **{f"adv_{w}": pl.Float64 for w in adv_windows},
        "mktcap": pl.Float64,
    }


# --- Reading the built table ----------------------------------------------------------------


def exists(root: Path, name: str) -> bool:
    return (root / name / "universe" / "manifest.json").exists()


def load(root: Path, name: str) -> tuple[pl.DataFrame, dict]:
    """A membership universe's table and manifest; raises if it hasn't been built."""
    dest = root / name / "universe"
    if not (dest / "manifest.json").exists():
        raise FileNotFoundError(f"{dest} missing; run gnns build-universe first")
    lf, manifest = store.open(dest)
    return lf.collect(), manifest


def mask(root: Path, name: str, filters: list[dict] | None = None) -> pl.DataFrame:
    """(timestamp, ticker) for every session at which a security is a member, after
    `filters` (`gnns.data.restrict`); `ticker` holds the security id, the node key."""
    u, _ = load(root, name)
    u = restrict.apply(u, filters or [])
    return u.select("timestamp", ticker="security_id").sort("timestamp", "ticker")


# --- The build ------------------------------------------------------------------------------


def build(universe: str, spec: dict, start: date, end: date, root: Path, config_dir: Path) -> Built:
    """Assemble a Datastream membership universe; raises listing every broken
    security-master or membership invariant. Everything else is for `gnns check-data`."""
    ex = load_extracts(root, start)
    crsp_last = _crsp_last(ex)
    if end > crsp_last:
        raise ValueError(
            f"data.end {end} is after CRSP's last date {crsp_last}: set data.end in "
            f"config/config.yaml to {crsp_last} or earlier (prices are adjusted with CRSP's "
            "factors, which end there)"
        )
    windows = fetch_windows_for(ex, spec["list_code"], start, end, config_dir)
    log.info("fetching Massive bars for %d symbols", windows.height)
    return assemble(universe, spec, start, end, ex, fetch_bars(windows), config_dir)


def load_extracts(root: Path, start: date | None = None) -> dict[str, pl.DataFrame]:
    """The cached WRDS extracts this build reads; raises if one predates a needed column
    or was fetched from a date after `start`."""
    ex = {}
    for name, cols in EXTRACTS.items():
        df, manifest = wrds.load(root, name)
        if missing := sorted(set(cols) - set(df.columns)):
            raise ValueError(f"WRDS extract {name} lacks {missing}; re-run gnns fetch-wrds")
        if start is not None and date.fromisoformat(manifest["start"]) > start:
            raise ValueError(
                f"WRDS extract {name} starts at {manifest['start']}, after this build's start "
                f"{start} (data.start minus the warm-up); re-run gnns fetch-wrds"
            )
        ex[name] = df
    return ex


def _crsp_last(ex: dict[str, pl.DataFrame]) -> date:
    last = ex["crsp_daily"]["dlycaldt"].max()
    assert isinstance(last, date)
    return last


def fetch_windows_for(
    ex: dict[str, pl.DataFrame], code: int, start: date, end: date, config_dir: Path
) -> pl.DataFrame:
    """(symbol, start, end) for every candidate spelling of each security's Datastream
    tickers, and for every override symbol."""
    overrides = security_master.read_overrides(config_dir / "universes" / OVERRIDES)
    sm = _derive(ex, overrides)
    ids = _securities(ex["ds_constituents"], code, start, end)
    windows = fetch_windows(ticker_windows(sm, ex["ds_names"], ids, start, end))
    extra = overrides.filter(pl.col("id_type") == "ticker_massive").select(
        symbol="value",
        start=pl.col("valid_from") - timedelta(FETCH_PAD_DAYS),
        end=pl.col("valid_to").fill_null(end) + timedelta(FETCH_PAD_DAYS),
    )
    return (
        pl.concat([windows, extra])
        .group_by("symbol")
        .agg(pl.col("start").min(), pl.col("end").max())
        .sort("symbol")
    )


def _derive(ex: dict[str, pl.DataFrame], overrides: pl.DataFrame | None = None) -> pl.DataFrame:
    return security_master.derive(
        ex["ds_names"],
        ex["ds_tickers"],
        ex["ds_cusips"],
        ex["crsp_security"],
        _crsp_last(ex),
        overrides,
    )


def _securities(constituents: pl.DataFrame, code: int, start: date, end: date) -> list[str]:
    """Every security on any list from the last list on or before `start` to `end`."""
    members = membership.list_members(constituents, code, start, end)
    return sorted(members["security_id"].unique())


def assemble(
    universe: str,
    spec: dict,
    start: date,
    end: date,
    ex: dict[str, pl.DataFrame],
    bars: pl.DataFrame,
    config_dir: Path,
) -> Built:
    """The universe's datasets from the extracts and Massive's unadjusted `bars`
    (`symbol, date, timestamp, open, high, low, close, volume, vwap`)."""
    crsp_last = _crsp_last(ex)
    code = spec["list_code"]
    adv_windows = tuple(spec.get("adv_windows", DEFAULT_ADV_WINDOWS))
    overrides = security_master.read_overrides(config_dir / "universes" / OVERRIDES)
    sm = _derive(ex, overrides)
    ids = _securities(ex["ds_constituents"], code, start, end)
    bars = bars.filter(pl.col("date").is_between(start - timedelta(FETCH_PAD_DAYS), end))
    sessions = bars.filter(pl.col("date").is_between(start, end))["date"].unique().sort()
    linked = security_master.apply_overrides(sm, overrides)
    ends = crsp_ends(linked, ex["crsp_delistings"], ex["crsp_daily"], crsp_last)

    # Symbols: Datastream ticker intervals -> Massive symbols -> one symbol per session.
    tw = ticker_windows(sm, ex["ds_names"], ids, start, end)
    chosen = extend_to_crsp_end(choose_symbols(tw, bars), ends)
    sm = pl.concat([sm, runs(assign_symbols(chosen, bars, sessions))])
    sm = security_master.apply_overrides(sm, overrides).sort("security_id", "id_type", "valid_from")
    if problems := security_master.violations(sm.filter(pl.col("security_id").is_in(ids))):
        raise ValueError(_listing("identifier invariants broken", problems))

    # Raw bars: one per (security, session), invalid ones dropped, cut at CRSP's delisting.
    used = sessions_for(sm.filter(pl.col("security_id").is_in(ids)), sessions)
    raw = used.join(bars, on=["symbol", "date"])
    invalid = raw.filter(bad_bars()).select("security_id", "date").sort("security_id", "date")
    raw = raw.filter(~bad_bars())
    raw, _ = cut_at_delisting(raw, ends)

    # Membership: per-list members (placeholders dropped) -> intervals -> member sessions.
    per_list = membership.list_members(ex["ds_constituents"], code, start, end)
    all_lists = membership.list_members(ex["ds_constituents"], code, date(1900, 1, 1), FAR)[
        "list_date"
    ]
    # A list entry Datastream gives no identity (no ticker, no CUSIP, on any date) is a
    # placeholder line (e.g. "APARTMENT INV. & MAN. PLACEHOLDER"), not a security.
    known = sm.filter(pl.col("id_type").is_in(["ticker_datastream", "cusip"]))["security_id"]
    placeholders = per_list.filter(~pl.col("security_id").is_in(known.unique().implode()))
    per_list = per_list.join(placeholders, on=["list_date", "security_id"], how="anti")
    iv = membership.intervals(per_list, all_lists)
    if problems := membership.violations(iv):
        raise ValueError(_listing("membership invariants broken", problems))
    members = member_sessions(iv, sessions)

    # The table: every session a security has a bar, member or not (feature lookbacks and
    # labels read bars outside membership), plus member sessions without a bar up to its
    # last bar (halts). `member` marks membership; identifiers are those valid each day.
    last_bar = raw.group_by("security_id").agg(last=pl.col("date").max())
    members = members.join(last_bar, on="security_id").filter(pl.col("date") <= pl.col("last"))
    keys = ["security_id", "date"]
    rows = (
        pl.concat([raw.select("timestamp", *keys), members.select("timestamp", *keys)])
        .unique(keys)
        .join(members.select(*keys, member=pl.lit(True)), on=keys, how="left")
        .with_columns(pl.col("member").fill_null(False))
        .sort("date")
        .join_asof(
            pl.DataFrame({"list_date": per_list["list_date"].unique().sort()}),
            left_on="date",
            right_on="list_date",
            strategy="backward",
        )
    )
    for id_type in ID_COLUMNS:
        rows = security_master.attach(rows, sm, id_type, key="security_id", date="date")
    rows = bridge_permno(rows)
    rows = rows.join(liquidity(raw, adv_windows), on=keys, how="left")
    rows = _carry_adv(rows, raw, adv_windows)
    rows = rows.join(market_caps(ex["crsp_daily"]), on=["permco", "date"], how="left")
    rows = carry_mktcap(rows, raw)
    table = rows.select(list(schema(adv_windows))).sort("timestamp", "security_id")

    dl = delistings(ends, raw)
    raw_out = raw.select("timestamp", "security_id", *BAR_COLS).sort("timestamp", "security_id")
    tickers = sorted(raw_out["security_id"].unique())
    list_dates = per_list["list_date"].unique().sort()
    per_day = table.filter("member").group_by("timestamp").len()["len"]
    summary = [
        f"{len(tickers)} securities, {raw_out.height:,} bars, {table.height:,} rows, "
        f"{table['member'].sum():,} member sessions "
        f"over {len(list_dates)} lists ({list_dates.min()} .. {list_dates.max()}), "
        f"{per_day.min()}-{per_day.max()} members per session (all share classes)",
        f"delistings: {dl.height} with a final value; run gnns check-data next",
    ]
    window = {"start": str(start), "end": str(end), "crsp_last": str(crsp_last)}
    manifests = {
        "universe": {
            "source": "datastream lists; crsp, datastream and massive identifiers; massive "
            "dollar volume; crsp market cap",
            "universe": universe,
            "list_code": code,
            "first_list": str(list_dates.min()),
            "last_list": str(list_dates.max()),
            "list_dates": len(list_dates),
            "adv_windows": list(adv_windows),
            "securities": len(tickers),
        }
        | window,
        "raw_bars": {
            "source": "massive unadjusted daily bars",
            "universe": universe,
            "tickers": tickers,
            # Bars breaking the OHLC invariants, dropped (gnns check-data lists them).
            "invalid_bars_dropped": [f"{r[0]} {r[1]}" for r in invalid.iter_rows()],
        }
        | window,
        "delistings": {
            "source": "crsp stkdelists and dsf_v2, re-based to the last massive close",
            "universe": universe,
            "crsp_last": str(crsp_last),
        },
    }
    return Built(table, raw_out, dl, manifests, summary)


# --- Massive --------------------------------------------------------------------------------


def _parallel(fn: Callable, items: list) -> list:
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(fn, items))


def fetch_bars(windows: pl.DataFrame) -> pl.DataFrame:
    """Unadjusted daily bars (with VWAP) for each `(symbol, start, end)` window."""

    def one(row: tuple) -> pl.DataFrame:
        sym, lo, hi = row
        return massive.daily_bars(sym, lo, hi, adjusted=False, vwap=True)

    rows = list(windows.select("symbol", "start", "end").iter_rows())
    frames = [f for f in _parallel(one, rows) if f.height]
    if not frames:
        return _empty_bars()
    return (
        pl.concat(frames)
        .rename({"ticker": "symbol"})
        .with_columns(date=pl.col("timestamp").dt.date())
        .unique(["symbol", "date"], keep="first")
    )


def _empty_bars() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "timestamp": pl.Datetime("us", TZ),
            "symbol": pl.String,
            **dict.fromkeys(BAR_COLS, pl.Float64),
            "date": pl.Date,
        }
    )


# --- Symbols: which Massive ticker carries each security's bars on each session ------------


def ticker_windows(
    sm: pl.DataFrame, ds_names: pl.DataFrame, ids: list[str], start: date, end: date
) -> pl.DataFrame:
    """Each security's Datastream ticker intervals in [start, end], numbered `k` in date
    order, with the Massive spellings to try (`candidates`)."""
    classes = (
        ds_names.select(
            security_id=security_master.security_ids(pl.col("infocode")),
            cls=pl.col("dsqtname").str.contains(CLASS_MARK.pattern),
        )
        .group_by("security_id")
        .agg(pl.col("cls").any())
    )
    t = (
        sm.filter((pl.col("id_type") == "ticker_datastream") & pl.col("security_id").is_in(ids))
        .select(
            "security_id", ticker="value", vf="valid_from", vt=pl.col("valid_to").fill_null(FAR)
        )
        .filter((pl.col("vt") >= start) & (pl.col("vf") <= end))
        .with_columns(
            vf=pl.max_horizontal("vf", pl.lit(start)), vt=pl.min_horizontal("vt", pl.lit(end))
        )
        .join(classes, on="security_id", how="left")
        .sort("security_id", "vf")
        .with_columns(k=pl.int_range(pl.len()).over("security_id"))
    )
    return t.with_columns(
        candidates=pl.struct("ticker", "cls").map_elements(
            lambda r: spellings(r["ticker"], bool(r["cls"])), return_dtype=pl.List(pl.String)
        )
    )


def spellings(ticker: str, has_class: bool) -> list[str]:
    """Massive spellings to try for a Datastream ticker: as written, plus `BRK.B` for a
    class share written `BRKB`, or `BRKB` for one written `BRK.B`."""
    out = [ticker]
    if "." in ticker:
        out.append(ticker.replace(".", ""))
    elif has_class and len(ticker) >= 2:
        out.append(f"{ticker[:-1]}.{ticker[-1]}")
    return out


def fetch_windows(tw: pl.DataFrame) -> pl.DataFrame:
    """(symbol, start, end): the date range to fetch for each candidate spelling."""
    pad = timedelta(days=FETCH_PAD_DAYS)
    return (
        tw.explode("candidates")
        .group_by(symbol="candidates")
        .agg(start=pl.col("vf").min() - pad, end=pl.col("vt").max() + pad)
        .sort("symbol")
    )


def choose_symbols(tw: pl.DataFrame, bars: pl.DataFrame) -> pl.DataFrame:
    """Each ticker interval's Massive symbol: the candidate with the most bars inside the
    interval (null if none has any)."""
    counts = (
        tw.select("security_id", "k", "vf", "vt", symbol="candidates")
        .explode("symbol")
        .with_columns(order=pl.int_range(pl.len()).over("security_id", "k"))
        .join(bars.select("symbol", "date"), on="symbol", how="left")
        .group_by("security_id", "k", "symbol", "order")
        .agg(n=(pl.col("date").is_between(pl.col("vf"), pl.col("vt"))).sum())
        .filter(pl.col("n") > 0)
        .sort("security_id", "k", pl.col("n"), "order", descending=[False, False, True, False])
        .unique(["security_id", "k"], keep="first")
        .select("security_id", "k", "symbol")
    )
    return tw.select("security_id", "k", "ticker", "vf", "vt").join(
        counts, on=["security_id", "k"], how="left"
    )


def extend_to_crsp_end(chosen: pl.DataFrame, ends: pl.DataFrame) -> pl.DataFrame:
    """A delisted security's last ticker interval runs to its last CRSP trading day when
    Datastream ends the ticker up to BOUNDARY_DAYS earlier: Datastream often ends a dying
    ticker a day early, while Massive still has the bar."""
    last_k = pl.col("k") == pl.col("k").max().over("security_id")
    near = (pl.col("last_day") > pl.col("vt")) & (
        (pl.col("last_day") - pl.col("vt")).dt.total_days() <= BOUNDARY_DAYS
    )
    return (
        chosen.join(ends.select("security_id", "last_day"), on="security_id", how="left")
        .with_columns(
            vt=pl.when(last_k & pl.col("symbol").is_not_null() & near.fill_null(False))
            .then(pl.col("last_day"))
            .otherwise(pl.col("vt"))
        )
        .drop("last_day")
    )


def assign_symbols(
    intervals: pl.DataFrame, bars: pl.DataFrame, sessions: pl.Series
) -> pl.DataFrame:
    """(security_id, date, symbol) for every session inside a ticker interval.

    Away from a ticker change the interval's own symbol is used. Within BOUNDARY_DAYS of a
    change, the neighbouring interval's symbol is a candidate too, because Datastream
    sometimes switches a day early or late (`_resolve_boundaries` decides those days).
    """
    iv = intervals.sort("security_id", "k").with_columns(
        prev_sym=pl.col("symbol").shift(1).over("security_id"),
        next_sym=pl.col("symbol").shift(-1).over("security_id"),
        next_vf=pl.col("vf").shift(-1).over("security_id"),
    )
    days = pl.DataFrame({"date": sessions.unique().sort()})
    a = (
        days.join(iv, how="cross")
        .filter(pl.col("date").is_between("vf", "vt"))
        .with_columns(
            near_prev=pl.col("prev_sym").is_not_null()
            & ((pl.col("date") - pl.col("vf")).dt.total_days() < BOUNDARY_DAYS),
            near_next=pl.col("next_sym").is_not_null()
            & ((pl.col("next_vf") - pl.col("date")).dt.total_days() <= BOUNDARY_DAYS),
        )
    )
    close = bars.select("symbol", "date", "close")

    def with_close(col: str, name: str) -> pl.DataFrame:
        return close.rename({"symbol": col, "close": name})

    a = (
        a.join(with_close("symbol", "c_cur"), on=["symbol", "date"], how="left")
        .join(with_close("prev_sym", "c_prev"), on=["prev_sym", "date"], how="left")
        .join(with_close("next_sym", "c_next"), on=["next_sym", "date"], how="left")
        .sort("security_id", "date")
    )
    hard = (pl.col("near_prev") & pl.col("c_prev").is_not_null()) | (
        pl.col("near_next") & pl.col("c_next").is_not_null()
    )
    out = a.filter(~hard).select("security_id", "date", "symbol")
    if a.filter(hard).height:
        out = pl.concat([out, _resolve_boundaries(a.with_columns(hard=hard))])
    return out.sort("security_id", "date")


def _resolve_boundaries(a: pl.DataFrame) -> pl.DataFrame:
    """Boundary sessions where a neighbouring symbol has a bar, decided in date order.

    A neighbouring symbol is only borrowed if its close continues the security's previous
    chosen close (|log move| <= MAX_SEAM): at a handover the old or new symbol may belong
    to another security that day. Among the remaining candidates with a bar, the nearest
    close wins and the interval's own symbol wins ties (within 0.02); with none, the own
    symbol stands (no bar that session).
    """
    last_close: dict[str, float] = {}
    chosen = []
    for r in a.iter_rows(named=True):
        sid, d, own = r["security_id"], r["date"], r["symbol"]
        if not r["hard"]:
            if r["c_cur"] is not None:
                last_close[sid] = r["c_cur"]
            continue
        options: list[tuple[str, float]] = []
        if own is not None and r["c_cur"] is not None:
            options.append((own, r["c_cur"]))
        if r["near_prev"] and r["c_prev"] is not None:
            options.append((r["prev_sym"], r["c_prev"]))
        if r["near_next"] and r["c_next"] is not None:
            options.append((r["next_sym"], r["c_next"]))
        prev = last_close.get(sid)
        if prev is not None:
            options = [
                (s, c)
                for s, c in options
                if s == own or (c > 0 and abs(math.log(c / prev)) <= MAX_SEAM)
            ]
        if not options:
            pick = own
        elif prev is None:
            pick = own if own in dict(options) else options[0][0]
        else:
            dist = {s: abs(math.log(c / prev)) for s, c in options if c > 0}
            best = min(dist, key=lambda s: dist[s])
            pick = own if own in dist and dist[own] <= dist[best] + 0.02 else best
        chosen.append((sid, d, pick))
        c = dict(options).get(pick) if pick is not None else None
        if c is not None:
            last_close[sid] = c
    return pl.DataFrame(
        chosen,
        schema={"security_id": pl.String, "date": pl.Date, "symbol": pl.String},
        orient="row",
    )


def runs(assigned: pl.DataFrame) -> pl.DataFrame:
    """Session-by-session symbols -> security-master rows of id_type `ticker_massive`."""
    a = assigned.drop_nulls("symbol").sort("security_id", "date")
    return (
        a.with_columns(
            run=(pl.col("symbol") != pl.col("symbol").shift(1))
            .fill_null(True)
            .cum_sum()
            .over("security_id")
        )
        .group_by("security_id", "run", "symbol")
        .agg(valid_from=pl.col("date").min(), valid_to=pl.col("date").max())
        .select(
            "security_id",
            id_type=pl.lit("ticker_massive"),
            value="symbol",
            valid_from="valid_from",
            valid_to="valid_to",
            source=pl.lit("massive"),
        )
        .sort("security_id", "valid_from")
    )


def sessions_for(sm: pl.DataFrame, sessions: pl.Series) -> pl.DataFrame:
    """(security_id, date, symbol) from the final `ticker_massive` rows."""
    tm = sm.filter(pl.col("id_type") == "ticker_massive").select(
        "security_id", symbol="value", vf="valid_from", vt=pl.col("valid_to").fill_null(FAR)
    )
    return (
        pl.DataFrame({"date": sessions.unique().sort()})
        .join(tm, how="cross")
        .filter(pl.col("date").is_between("vf", "vt"))
        .select("security_id", "date", "symbol")
    )


def bad_bars() -> pl.Expr:
    """Bars breaking the OHLC invariants (docs/CONTRACTS.md, "prices.parquet")."""
    lo, hi = pl.min_horizontal("open", "close"), pl.max_horizontal("open", "close")
    return ~(
        (pl.col("low") > 0)
        & (pl.col("low") <= lo)
        & (hi <= pl.col("high"))
        & (pl.col("volume") >= 0)
    )


# --- CRSP: delistings and market cap --------------------------------------------------------


def crsp_ends(
    sm: pl.DataFrame, crsp_delist: pl.DataFrame, crsp_daily: pl.DataFrame, crsp_last: date
) -> pl.DataFrame:
    """Securities whose final PERMNO (the last one linked) CRSP delists by `crsp_last`:
    `(security_id, last_day, last_price, delret)`. `last_day` is that PERMNO's last CRSP
    trading day (its last daily row with a price that is not a delisting record) and
    `last_price` its price then. `delret` is CRSP's return from that price to the final
    value; where CRSP gives none but prices the delisting record (`dlydelflg = Y`), it is
    that price over `last_price`, minus 1, the way CRSP computes it for such delistings.
    Null if neither exists."""
    final = (
        sm.filter(pl.col("id_type") == "permno")
        .sort("security_id", "valid_from")
        .group_by("security_id")
        .agg(permno=pl.col("value").last())
    )
    dl = (
        crsp_delist.filter(pl.col("delistingdt") <= crsp_last)
        .select(permno=_permno("permno"), dd="delistingdt", delret="delret")
        .sort("dd")
        .unique("permno", keep="last")
    )
    flagged = pl.col("dlydelflg").fill_null("N") == "Y"
    daily = crsp_daily.with_columns(permno=_permno("permno"))
    traded = (
        daily.filter(pl.col("dlyprc").is_not_null() & ~flagged)
        .sort("dlycaldt")
        .group_by("permno")
        .agg(last_day=pl.col("dlycaldt").last(), last_price=pl.col("dlyprc").last().abs())
    )
    record = (
        daily.filter(flagged & pl.col("dlyprc").is_not_null())
        .sort("dlycaldt")
        .group_by("permno")
        .agg(record_price=pl.col("dlyprc").last().abs())
    )
    return (
        final.join(dl, on="permno")
        .join(traded, on="permno", how="left")
        .join(record, on="permno", how="left")
        .select(
            "security_id",
            last_day=pl.col("last_day").fill_null(pl.col("dd")),
            last_price="last_price",
            delret=pl.coalesce("delret", pl.col("record_price") / pl.col("last_price") - 1),
        )
        .sort("security_id")
    )


def delistings(ends: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
    """The delistings dataset (`ticker, last_bar, delret`): each delisted security's last
    Massive bar and the return from that bar's close to its final value, CRSP's last price
    × (1 + CRSP's delisting return). Massive stopping before CRSP's last trading day means
    the position can't be traded any more; the move to CRSP's last price is part of what it
    ends up worth (`gnns check-data` lists gaps longer than one session)."""
    final = (
        raw.sort("date")
        .group_by("security_id")
        .agg(last_bar=pl.col("timestamp").last(), last_close=pl.col("close").last())
    )
    return (
        ends.drop_nulls(["delret", "last_price"])
        .join(final, on="security_id")
        .select(
            ticker="security_id",
            last_bar="last_bar",
            delret=(1 + pl.col("delret")) * pl.col("last_price") / pl.col("last_close") - 1,
        )
        .sort("ticker")
    )


def _permno(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Int64).cast(pl.String)


def cut_at_delisting(raw: pl.DataFrame, ends: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Drop every bar after a delisted security's last CRSP trading day (e.g. OTC trading
    under a Q ticker): its delisting return is the final value. Returns the kept bars and,
    per security, the dropped ones."""
    r = raw.join(ends.select("security_id", "last_day"), on="security_id", how="left")
    after = pl.col("last_day").is_not_null() & (pl.col("date") > pl.col("last_day"))
    dropped = (
        r.filter(after)
        .group_by("security_id")
        .agg(
            bars=pl.len(),
            first=pl.col("date").min(),
            last=pl.col("date").max(),
            symbols=pl.col("symbol").unique().sort().str.join(","),
        )
        .sort("security_id")
    )
    return r.filter(~after).drop("last_day"), dropped


def market_caps(crsp_daily: pl.DataFrame) -> pl.DataFrame:
    """(permco, date, mktcap): each company's market cap in dollars, the sum of `dlycap`
    over every security of the PERMCO CRSP prices that day (each listed share class).
    Not filtered by CRSP's security type: a member's own record can be typed a fund."""
    return (
        crsp_daily.filter(
            pl.col("dlycap").is_not_null() & (pl.col("dlydelflg").fill_null("N") != "Y")
        )
        .group_by(permco=_permno("permco"), date="dlycaldt")
        .agg(mktcap=pl.col("dlycap").sum() * CAP_UNIT)
    )


# --- Membership rows, liquidity, coverage ---------------------------------------------------


def member_sessions(iv: pl.DataFrame, sessions: pl.Series) -> pl.DataFrame:
    """(timestamp, security_id, date) for every session at which a security is a member."""
    ts = sessions.to_frame("date").select(membership.closes(pl.col("date")))["date"]
    return (
        membership.member_rows(iv, ts)
        .select("timestamp", security_id="ticker", date=pl.col("timestamp").dt.date())
        .sort("timestamp", "security_id")
    )


def liquidity(raw: pl.DataFrame, windows: tuple[int, ...]) -> pl.DataFrame:
    """(security_id, date, dollar_volume, adv_<w>...) on each bar: `vwap × volume` (`close ×
    volume` where Massive gives no VWAP) and its trailing mean over the last `w` bars up to
    and including the date (fewer at the start of a security's history)."""
    dv = pl.coalesce(pl.col("vwap"), pl.col("close")) * pl.col("volume")
    return (
        raw.sort("security_id", "date")
        .select("security_id", "date", dollar_volume=dv)
        .with_columns(
            pl.col("dollar_volume")
            .rolling_mean(w, min_samples=1)
            .over("security_id")
            .alias(f"adv_{w}")
            for w in windows
        )
    )


def _carry_adv(rows: pl.DataFrame, raw: pl.DataFrame, windows: tuple[int, ...]) -> pl.DataFrame:
    """On a member session without a bar (a halt), each `adv_<w>` is the last bar's."""
    cols = [f"adv_{w}" for w in windows]
    if not rows.filter(pl.col(cols[0]).is_null()).height:
        return rows
    last = (
        liquidity(raw, windows)
        .select("security_id", "date", *(pl.col(c).alias(f"_{c}") for c in cols))
        .sort("date")
    )
    return (
        rows.sort("date")
        .join_asof(last, on="date", by="security_id", strategy="backward", check_sortedness=False)
        .with_columns(pl.coalesce(c, f"_{c}").alias(c) for c in cols)
        .drop(f"_{c}" for c in cols)
    )


def bridge_permno(rows: pl.DataFrame) -> pl.DataFrame:
    """A single row without a PERMNO between two rows with the same one gets that PERMNO,
    its PERMCO and its CRSP ticker: Datastream and CRSP date a CUSIP change one session
    apart, and the CUSIP link fails for that session."""
    cols = ["permno", "permco", "ticker_crsp"]
    prev, nxt = (pl.col("permno").shift(n).over("security_id") for n in (1, -1))
    fill = pl.col("permno").is_null() & (prev == nxt).fill_null(False)
    return rows.sort("security_id", "date").with_columns(
        pl.when(fill).then(pl.col(c).shift(1).over("security_id")).otherwise(pl.col(c)).alias(c)
        for c in cols
    )


def carry_mktcap(rows: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
    """On a session without a bar (a halt), `mktcap` is the last bar's: CRSP has no price
    that day. Never filled from a later day."""
    keys = ["security_id", "date"]
    bar = raw.select(keys).with_columns(_bar=pl.lit(True))
    r = (
        rows.join(bar, on=keys, how="left")
        .with_columns(pl.col("_bar").fill_null(False))
        .sort("security_id", "date")
        .with_columns(_grp=pl.col("_bar").cast(pl.Int32).cum_sum().over("security_id"))
    )
    last = pl.col("mktcap").first().over("security_id", "_grp")
    fill = ~pl.col("_bar") & pl.col("mktcap").is_null() & (pl.col("_grp") > 0)
    return r.with_columns(mktcap=pl.when(fill).then(last).otherwise("mktcap")).drop("_bar", "_grp")


def _listing(title: str, problems: list[str], limit: int = 40) -> str:
    more = f"\n  ... and {len(problems) - limit} more" if len(problems) > limit else ""
    return f"{title} ({len(problems)}):\n  " + "\n  ".join(problems[:limit]) + more
