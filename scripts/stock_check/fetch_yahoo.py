"""Build the stock check's price dataset from Yahoo's public chart endpoint (free, no key).

    python scripts/stock_check/fetch_yahoo.py

Downloads daily bars for every ticker in tickers.csv over config.yaml's `data.start` to
`data.end`, one request per ticker about a second apart. Raw responses are kept in
data/_yahoo_raw/ and reused, so a rerun downloads only what is missing. Writes
data/largecap99/1d (prices.parquet + manifest.json) through `store.validate` and
`store.write`, like `gnns build-data`. OHLC are multiplied by adjclose / close, the same
backward dividend factor `store.adjust` applies to Massive's bars; stamps are 16:00 New York
on each session date. A ticker Yahoo has no data for is skipped and reported. Prints counts
only, never prices.
"""

import csv
import json
import time
from datetime import UTC, date, datetime
from datetime import time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import requests

from gnns.config import ROOT, git_sha, load_config
from gnns.data import store

HERE = Path(__file__).parent
UNIVERSE = "largecap99"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research client)"}
NY = ZoneInfo("America/New_York")
PRICE = ("open", "high", "low", "close", "adjclose", "volume")


def tickers() -> list[str]:
    with open(HERE / "tickers.csv", newline="") as f:
        return [row["ticker"] for row in csv.DictReader(f)]


def download(raw: Path, symbols: list[str], start: date, end: date) -> None:
    """Fetch each symbol's daily bars once into raw/<symbol>.json."""
    params = {
        "period1": int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp()),
        "period2": int(datetime(end.year, end.month, end.day, 23, 59, tzinfo=UTC).timestamp()),
        "interval": "1d",
        "events": "div,splits",
    }
    for symbol in symbols:
        path = raw / f"{symbol}.json"
        if path.exists():
            continue
        resp = requests.get(URL.format(symbol=symbol), params=params, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            path.write_text(resp.text, encoding="utf-8")
        else:
            print(f"{symbol}: HTTP {resp.status_code}, skipped", flush=True)
        time.sleep(1.0)


def bars(path: Path, symbol: str, start: date, end: date) -> pl.DataFrame | None:
    """One ticker's adjusted bars in the project's price schema, or None without data."""
    result = json.loads(path.read_text(encoding="utf-8"))["chart"]["result"][0]
    stamps = result.get("timestamp") or []
    quote = result["indicators"]["quote"][0]
    adj = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    if not stamps or adj is None:
        return None
    df = pl.DataFrame(
        {
            "date": [datetime.fromtimestamp(s, NY).date() for s in stamps],
            **{c: adj if c == "adjclose" else quote[c] for c in PRICE},
        },
        schema_overrides={c: pl.Float64 for c in PRICE},
    )
    df = (
        df.drop_nulls()
        .filter(pl.col("date").is_between(start, end))
        .filter((pl.col("close") > 0) & (pl.col("adjclose") > 0) & (pl.col("low") > 0))
        .unique("date", keep="last")
        .sort("date")
    )
    factor = pl.col("adjclose") / pl.col("close")
    df = df.with_columns(pl.col(c) * factor for c in ("open", "high", "low", "close"))
    # Yahoo rounds each price on its own; widen high and low to contain open and close.
    df = df.with_columns(
        pl.max_horizontal("high", "open", "close").alias("high"),
        pl.min_horizontal("low", "open", "close").alias("low"),
    )
    return df.select(
        pl.col("date")
        .dt.combine(clock(16))
        .dt.replace_time_zone("America/New_York")
        .cast(pl.Datetime("us", "America/New_York"))
        .alias("timestamp"),
        pl.lit(symbol).alias("ticker"),
        "open",
        "high",
        "low",
        "close",
        "volume",
    )


def main() -> None:
    cfg = load_config()
    start, end = cfg["data"]["start"], cfg["data"]["end"]
    raw = ROOT / cfg["data_root"] / "_yahoo_raw"
    raw.mkdir(parents=True, exist_ok=True)
    symbols = tickers()
    download(raw, symbols, start, end)
    frames = [
        f
        for s in symbols
        if (raw / f"{s}.json").exists()
        and (f := bars(raw / f"{s}.json", s, start, end)) is not None
    ]
    prices = pl.concat(frames).sort("timestamp", "ticker")
    kept = sorted(prices["ticker"].unique().to_list())
    store.validate(prices, kept, start, end)
    dest = ROOT / cfg["data_root"] / UNIVERSE / "1d"
    store.write(
        prices,
        dest,
        {
            "source": "yahoo chart endpoint (stock check, not the project's source)",
            "universe": UNIVERSE,
            "bar": "1d",
            "start": str(start),
            "end": str(end),
            "tickers": kept,
            "built_at": datetime.now(UTC).isoformat(),
            "git_sha": git_sha(),
        },
    )
    missing = sorted(set(symbols) - set(kept))
    print(f"{len(kept)} of {len(symbols)} tickers, {len(prices)} rows, missing {missing}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
