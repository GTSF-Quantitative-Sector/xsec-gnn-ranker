# Contracts

Locked interfaces between pipeline stages. Changing anything here means updating every
consumer. Status: **DRAFT** — finalize after the first dry run.

## Time and units

- Every length (window, horizon, rebalance interval, train/test fold, purge) is an
  integer count of **bars**, never a calendar unit. Config keys carry a `_bars` suffix,
  e.g. `window_bars: 60`.
- Bar size is a property of the dataset only, written `<int><unit>` with unit `m` or `d`
  (`1d`, `1m`, `65m`). Nothing downstream of the loader uses timedeltas or calendar math.
- Bars are counted on the dataset's **bar axis**: the sorted unique timestamps across all
  tickers in the file. Windows are positions on this axis, not per-ticker row counts.
- Timestamps mark the **end** of the bar, tz-aware `America/New_York`. Data stamped `t`
  is known at `t`; using rows with `timestamp <= t` is look-ahead-safe. Daily bars are
  stamped 16:00 ET, including early-close days (conservative).
- **Date range and warm-up.** `data.start` is the first evaluated date: snapshots begin at
  the first bar on or after it, and the `horizon_bars` grid is counted from there.
  Datasets start earlier by a warm-up, the longest lookback anything needs: the largest
  `features.min_history_bars` across `config/graphs/*.yaml` (and the selected graph's),
  and each membership universe's longest `adv_windows`, in bars (`gnns.data.window`).
  The builds and `gnns fetch-wrds` turn it into calendar days generously (1.5 per bar).
  `gnns build-graphs` raises if fewer than the graph's `min_history_bars` bars precede
  `data.start`. Folds are laid out from the first snapshot, so the warm-up never becomes
  a fold.
- Annualization is the only calendar-aware step: `bars_per_year` is derived from bar size
  in one function (`1d` → 252, `65m` → 6 × 252), from the one year length
  `metrics.TRADING_DAYS`.

## Point-in-time inputs

Every table a graph builder reads (prices, features, and any construction-specific
source: commodity prices, BEA tables, filings, earnings events, news sentiment) has a
tz-aware `America/New_York` column **`timestamp` meaning when the row became known**.

- The loader that produces a source sets `timestamp` and owns its correctness, with its
  own look-ahead test. Examples: bar end for prices; release date for BEA tables; filing
  date (not period end) for filings; publication time for news.
- Sources that only give a date use a conservative documented rule (e.g. a filing dated
  `D` is known at `D` 16:00).
- Revised data is one row per version, each with its own `timestamp`.
- Data that never changes is stamped with the earliest date in the dataset.
- Builders never read a source directly. The GraphBuilder base class sorts each input by
  `timestamp` once, then passes `build_at(t, inputs)` only the rows each builder declared:
  for a lookback of `L` bars, rows with `axis[i - L] < timestamp <= t` (all rows
  `<= t` for `L = None`), where `axis[i] = t` on the universe's bar axis. For bar-aligned
  data that is exactly the `L` bars ending at `t`; irregular rows (news, filings) between
  bars fall into the next bar.
- Correct timestamps do not cover leaks inside a source's own construction, e.g. a
  sentiment model trained on later articles scoring earlier ones. Note these per source.

## Storage layout

**Every dataset** (prices, benchmarks, and any construction-specific source) is one folder
holding its data file (Parquet) and one `manifest.json` with the core fields ("manifest.json"
below). `data/` is gitignored.

Price datasets: one per (universe, bar size). Each universe is defined in
`config/universes/<universe>.yaml`, whose `kind` is one of:
- `list`: fixed `tickers`; every ticker is a node on every date it has a bar;
- `membership`: members change over time ("Membership universes" below).

**The central equity universe** is the membership universe `sp500`. Every construction's
tradeable nodes are this universe or a subset of it; other node types (macro factors,
commodities, …) come from construction-specific sources. Benchmarks live in their own
`benchmarks` list universe, built on the same bar size and range, and never appear in a
construction's universe. The `sector_etfs` list universe stays for the existing dummy
construction.

    data/<universe>/<bar>/
      prices.parquet
      manifest.json
    data/<universe>/universe/         # membership universes only: the universe table
      universe.parquet
      manifest.json
    data/<universe>/raw_bars/         # membership universes only: unadjusted bars
      raw_bars.parquet
      manifest.json
    data/<universe>/delistings/       # membership universes only
      delistings.parquet
      manifest.json
    data/<universe>/checks.csv        # membership universes only: gnns check-data's open issues
    data/wrds/<extract>/              # raw WRDS extracts the datasets above are built from
      <extract>.parquet
      manifest.json

WRDS extracts are written only by `gnns fetch-wrds`, which connects to WRDS (and may wait
for a Duo approval). `gnns build-universe` builds a membership universe's table, raw bars
and delistings from them and Massive; `gnns build-data` adjusts the
raw bars into prices. Neither connects to WRDS. Extracts and everything built from them
stay under `data/` and are never committed. The builds apply uniform rules and fail only on
output that would be invalid; everything else to look at is listed by `gnns check-data`
("Data checks"), and fixed in the reviewed overrides file ("Identifiers") or accepted in
the reviewed accepted-issues file ("Data checks").

A construction-specific source is a folder under the data root, named in its graph file's
`sources:` (e.g. `data/macro/` with `macro.parquet` and `manifest.json`). A source whose
entry names a `kind` is built by `gnns build-data` while that graph is selected: the kind
selects a fetch function in `gnns.data.build.SOURCES`
(`fetch(spec, start, end, axis) -> (data, manifest fields)`, where `axis` is the bar axis
of the graph's universe from the same build, which must be in `data.universes`), which
validates and returns the dataset unwritten, and the build writes it as
`<path>/<source name>.parquet` together with the universes. Its manifest adds `bar`, `start` and `end` to the source's own fields.
Columns and fields per source are in that construction's doc (`docs/graphs/<name>.md`,
"Datasets needed"). A source without a `kind` is a dataset something else builds, e.g. the
universe table or the benchmarks read by `features_only`.

A dataset is rebuilt in full, never appended to: new splits/dividends rescale history.
Writes are atomic (write temp, then rename), and nothing is written if validation fails.

## prices.parquet

Long format, one row per (timestamp, ticker), sorted by `timestamp` then `ticker`.

| Column | Arrow type | Notes |
| :-- | :-- | :-- |
| `timestamp` | `timestamp[us, America/New_York]` | bar end |
| `ticker` | `string` | as listed in the universe |
| `open`, `high`, `low`, `close` | `float64` | split- and dividend-adjusted |
| `volume` | `float64` | split-adjusted |

**Adjustment.** OHLC = Massive split-adjusted bars (`adjusted=true`) × the
`historical_adjustment_factor` of the first dividend whose `ex_dividend_date` is after the
bar's date (1.0 if none). Prices are adjusted as of `built_at`; levels differ between
builds but returns do not.

**Membership universes** adjust per `security_id`, because Massive adjusts per ticker and
never across a ticker change. OHLC = the universe's raw bars (`raw_bars.parquet`: Massive's
unadjusted daily bars, fetched for the ticker valid on each date) × the product of the CRSP
factors of every later distribution day of the security. Volume is divided by the same
product's share part.

- **A distribution** in CRSP's `stkdistributions` counts if its ex-date falls inside the
  span the universe table links the security to that PERMNO (its first to last row with
  it), whatever its type. One after that span is the stock's ending (a merger's payout),
  which its delisting return covers.
- **It takes effect** on the PERMNO's first CRSP day with a price on or after the ex-date,
  so an ex-date on a day without trading (a market closure such as 2012-10-29, a halt)
  moves to the next trading day. The day's factor is CRSP's for the whole day,
  `abs(price) / (abs(previous price) × (1 + total return))`, counted once however many
  distributions take effect that day. That one formula covers cash and stock dividends,
  splits, spinoffs and returns of capital. Its share part is the product of
  `1 / (1 + disfacshr)` over those distributions.
- **A CRSP record switch** (the security's PERMNO changes, e.g. in a reorganization CRSP
  books as the old record's delisting) is an event on the security's first bar after the
  old record's last linked day, with the factor `close[next] / (close[last] × (1 +
  delret))` (Massive's unadjusted closes, the old record's delisting return): the return
  across the switch equals that delisting return, like a split. A reviewed
  `switch_ratio` overrides row (new shares per old share, dated the event day) replaces
  the factor with `1 / ratio`, for deals where CRSP's delisting return isn't what a share
  trading up to the switch received (CRSP books cash electors' prorated consideration).
  Without either, or without a bar on both sides, there is no event.
- Listed by `gnns check-data`, never applied: days whose CRSP factor is off 1 by more than
  1e-4 without a distribution, and distributions with no priced CRSP day inside the span.
- **The data ends at CRSP's last date:** `data.end` may not be later (both builds raise).
  Extending past it is issue #24.
- `gnns check-data` prints the share of member sessions on which the adjusted close-to-close
  return matches CRSP's `dlyret`, and lists the ones off by more than 0.1% that a bad Massive
  close doesn't explain.

**Missing bars** are absent rows, not NaN rows. Consumers that need a dense
bar-axis × ticker matrix pivot and get NaN where a ticker has no bar.

**Invariants** (checked before write):
- no null values
- `(timestamp, ticker)` is unique
- `0 < low <= min(open, close)` and `max(open, close) <= high`
- `volume >= 0`
- every `ticker` is in `manifest.tickers`; every `timestamp` is in `[start, end]`
- every ticker in `manifest.tickers` has at least one row

## Membership universes

A membership universe's file names its constituent list and the windows of its liquidity
columns:

    # config/universes/sp500.yaml
    kind: membership
    source: datastream            # tr_ds_equities.ds2constmth (month-end lists)
    list_code: 4408               # S&P 500 (LS&PCOMP)
    adv_windows: [20, 63]         # trailing bars for the adv_<w> columns

**Node key.** Its node key is `security_id`: the Datastream infocode, written as a decimal
string. It is stored in the `ticker` column of the universe's price dataset (and so of
labels and predictions), so every consumer works unchanged; in these datasets "ticker"
means "node key".

**Membership.** A list dated `d` (the source's month-end, a trading day) is known at `d`
16:00. A security is a member at `t` from 16:00 on the first list date of a run of
consecutive lists it is on, until 16:00 on the next list date it is not on (open if it is on
the latest list). The source's own end dates are not used: on the latest list they are
placeholders. List dates are the source spells' start and end dates; a month-end on which
nothing changed is not one, and membership carries over it. Every share class on a list is
a member; narrowing to one class per company is a restriction (below).

- A list entry the source gives no identity (no ticker and no CUSIP on any date, e.g.
  Datastream's "APARTMENT INV. & MAN. PLACEHOLDER") is not a security: it is dropped
  (`gnns check-data` lists list entries missing from the table).
- Invariants (`gnns build-universe` fails, listing violations): one security's membership
  intervals don't overlap and each ends after it starts. Member sessions without a Massive
  symbol or bar are listed by `gnns check-data`.

### universe.parquet

The universe table: one row per security per session it trades, member or not, sorted by
`timestamp`, then `security_id`. Its securities are every one on a list in `[start, end]`;
its rows are every session with a bar, plus member sessions without one up to the
security's last bar (halts). Non-member rows exist because feature lookbacks and labels
read bars outside membership; they carry the identifiers valid on their own date (e.g. the
ticker a security had before it joined). `member` marks membership; restrictions rank
members only.

| Column | Arrow type | Notes |
| :-- | :-- | :-- |
| `timestamp` | `timestamp[us, America/New_York]` | the session close (16:00); every value in the row is known then |
| `security_id` | `string` | Datastream infocode |
| `list_date` | `date` | the latest list on or before the session (the one membership follows) |
| `member` | `bool` | a member at the session (rules above) |
| `ticker_massive`, `ticker_datastream`, `ticker_crsp`, `cusip`, `isin`, `company`, `permno`, `permco` | `string`, nullable | the value valid on the session's date ("Identifiers"). A single row without a `permno` between two rows with the same one gets that `permno`, `permco` and `ticker_crsp`: Datastream and CRSP date a CUSIP change one session apart |
| `dollar_volume` | `float64`, nullable | Massive VWAP × volume of the session's unadjusted bar (close × volume where Massive has no VWAP); null without a bar |
| `adv_<w>` | `float64` | mean `dollar_volume` over the security's last `w` bars up to and including the session (fewer at the start of its history in the dataset); on a session without a bar, the last bar's value |
| `mktcap` | `float64`, nullable | CRSP `dlycap` summed over every security of the PERMCO CRSP prices that day, in dollars: the company's market cap, the same on each of its share classes. On a session without a bar (a halt), the last bar's value; never filled from a later day |

Manifest fields: `universe`, `list_code`, `first_list`, `last_list` (ISO dates),
`list_dates` (count), `adv_windows`, `securities` (count), `start`, `end`, `crsp_last`.

### raw_bars.parquet

`(timestamp, security_id, open, high, low, close, volume, vwap)`: Massive's unadjusted
daily bars, one per security per session in `[start, end]`, fetched under the table's
`ticker_massive` on that date (`vwap` nullable). Bars breaking the OHLC invariants are
dropped and named in the manifest's `invalid_bars_dropped` (`"<security_id> <date>"`). A
delisted security's bars end at its last CRSP trading day (below); later bars, e.g. OTC
trading under a `Q` ticker, are dropped. Manifest fields: `universe`, `start`, `end`,
`crsp_last`, `tickers`, `invalid_bars_dropped`.

### delistings.parquet

One row per security whose final PERMNO (the last one linked) CRSP delists by its last date
with a final value.

| Column | Arrow type | Notes |
| :-- | :-- | :-- |
| `ticker` | `string` | the security's node key (`security_id`) |
| `last_bar` | `timestamp[us, America/New_York]` | its last Massive bar: at most its last CRSP trading day (the PERMNO's last daily row with a price that is not a delisting record) |
| `delret` | `float64` | the return from that bar's close to the final value |

- **Final value** = CRSP's price on its last trading day × (1 + CRSP's delisting return).
  Where CRSP gives no delisting return but prices its delisting record (`dlydelflg = Y`),
  the return is that price over the last-day price, minus 1, the way CRSP computes it for
  such delistings. Without either there is no row; its labels across the stop stay missing.
- **Massive is the only price source for trading:** when Massive's bars stop before CRSP's
  last trading day, the position can't be traded after the last bar, and the move from
  that close to CRSP's last price is part of what it ends up worth. A Datastream ticker
  that ends up to 7 days before CRSP's last trading day is extended to it, so Massive's
  bar on that day is used when it exists. `gnns check-data` lists gaps of more than one
  session for review.

Manifest fields: `universe`, `crsp_last` (ISO date).

### Restrictions

A construction narrows its membership universe in its graph file, applied in order
(`gnns.data.restrict`):

    universe_filters:
      - one_class_per_company: {by: adv_63}
      - top_n: {by: mktcap, n: 100}

| Filter | Arguments | Keeps |
| :-- | :-- | :-- |
| `one_class_per_company` | `by` (default `adv_63`), `at` (default `list_date`) | per company and decision, the security with the highest `by` (a security without a company is its own) |
| `top_n` | `by`, `n`, `at` (default `timestamp`) | per decision, the `n` securities with the highest `by`; a null is never kept |

- `at: timestamp` decides every session on that session's values; `at: list_date` decides
  once per list, on the values of each security's first row of that list's period, and
  holds until the next list.
- Ties go to the lower `security_id`. `by` may be any column of the table.
- Every `by` column is known at the row's `timestamp`, so a filter at `t` uses nothing
  after `t`.

## Identifiers

`gnns build-universe` builds one dated translation table (`gnns.data.security_master`) from
`security_id` (the primary key) to every other identifier, corrects it with the overrides
file, checks it, and reads each row's identifiers off it. It is not stored: the universe
table carries its values on every session a security trades. Code never joins sources on
raw tickers; it translates on the date in question.

Its rows are `(security_id, id_type, value, valid_from, valid_to, source)`, dates inclusive,
`valid_to` null = still valid, `source` one of `datastream`, `crsp`, `massive`, `override`.

| `id_type` | Source | Use |
| :-- | :-- | :-- |
| `cusip` | Datastream `ds2cusipchg` (8 characters) | the link to CRSP |
| `isin` | Datastream | reference |
| `company` | Datastream company code | one class per company |
| `permno`, `permco` | CRSP, via the `cusip` valid on the date | CRSP data (distribution factors, delisting returns, market cap, checks) |
| `ticker_crsp` | CRSP | reference |
| `ticker_datastream` | Datastream `ds2mnemchg` (dated ticker history; an end of 2079-06-05 means open) | source of `ticker_massive` |
| `ticker_massive` | `ticker_datastream` on the date, in the Massive spelling with the most bars in that ticker's interval (as written, or with `.` added or removed for a share class: `BRKB` → `BRK.B`). Within 7 days of a ticker change the neighbouring interval's symbol is a candidate too (Datastream sometimes switches a day early or late, and at a handover a symbol may still or already belong to another security): a neighbouring symbol is used only if its close is within a 20% log move of the security's previous close, and among candidates with a bar the nearest close wins, the interval's own symbol on ties within 0.02 | fetching Massive bars |

- Each `id_type` is derived by one documented rule. Rows in the reviewed, tracked
  `config/universes/overrides.csv` (`security_id, id_type, value, valid_from, valid_to,
  note`) replace derived rows for the same `security_id` and `id_type` on the dates they
  cover; an empty `value` only removes. A `ticker_massive` override's symbol is also
  fetched. A row with `id_type = switch_ratio` sets a CRSP record
  switch's terms ("prices.parquet"): `value` is the new shares per old share, `valid_from`
  the event day. The project skill `data-issues` is the procedure for
  researching issues and proposing rows.
- Invariants (the build fails, listing violations; messages name securities, types and
  dates, never values): a security has at most one value per `id_type` on any date; a
  `cusip`, `isin`, `permno` or ticker value points to at most one security on any date
  (`company` and `permco` may be shared by several securities). Member sessions without a
  `permno` (after the one-row bridge in "universe.parquet") are listed by `gnns
  check-data`; they get no CRSP market cap.
- Identifier history is used only to locate data, never as a model input, so using a later
  rename to find earlier bars reveals nothing about returns.

## Loading

Every dataset read goes through `gnns.data.store`; nothing reads a dataset's Parquet
directly.

- `store.open(dest) -> (pl.LazyFrame, dict)` reads one dataset folder: its data file,
  lazily, and its manifest. It raises, naming the folder and "rebuild the dataset", if
  `manifest.json` is missing or lacks a core field. There is no hash check on read: the
  pipeline always writes the data file and its manifest together, and the logged
  `sha256` identifies the data version in each run.
- `store.load(root, universe, bar, start=None, end=None) -> pl.LazyFrame` opens one price
  dataset, optionally filtered to bar dates in `[start, end]`, and drops the manifest.
- `universe.load(root, universe) -> (pl.DataFrame, dict)` reads a membership universe's
  table and manifest (raising "run gnns build-universe first" if it is missing);
  `universe.mask(root, universe, filters) -> pl.DataFrame` returns `(timestamp, ticker)` for
  every session at which a security is a member after the graph's `universe_filters`
  (`restrict.apply(table, filters)`, which keeps member rows first). To translate an
  identifier on a date, filter the table on that date and column.
- `store.write(df, dest, manifest, file="prices.parquet")` writes the data file and the
  manifest atomically, adding `file`, `rows` and `sha256`. It refuses a manifest without
  the other core fields.
- A construction-specific source's loader (in `gnns.data`) calls `store.open`, then adds
  only its own checks.

The engine is polars; consumers needing numpy or pandas convert at the edge.

## manifest.json

Core fields, in every dataset's manifest:

| Field | Type | Notes |
| :-- | :-- | :-- |
| `source` | str | where the data came from, e.g. `massive`, `fred` |
| `file` | str | the data file in the folder, e.g. `prices.parquet` |
| `rows` | int | row count of `file` |
| `sha256` | str | hash of `file` |
| `built_at` | str (ISO datetime, UTC) | when it was built; for prices, the adjustment reference date |
| `git_sha` | str | code version that built the dataset |

Each kind of dataset adds its own fields. Price datasets:

| Field | Type | Notes |
| :-- | :-- | :-- |
| `universe` | str | folder name |
| `bar` | str | e.g. `1d` |
| `start`, `end` | str (ISO date) | requested range, inclusive (`start` is `data.start` minus the warm-up) |
| `tickers` | list[str] | requested universe |

Every pipeline run logs to MLflow the manifest of each dataset it opened, as read when it
was opened (not re-read later), as `manifest_<name>.json`: `gnns train` logs `prices` and
each of the builder's sources; `gnns sweep` logs the same on every child run and on its
parent run; `gnns backtest` logs `backtest/manifest_benchmarks.json`.

## Data checks

`gnns check-data` (`gnns.data.checks`) runs every check on the built membership universe
and the cached WRDS extracts, prints a table (check, open issues, accepted issues) and the
CRSP return match, and writes the open issues to `data/<universe>/checks.csv`
(`check, security_id, first, last, detail`), replacing the last run's. Run it after each
raw build. Checks cover member sessions from `data.start` unless noted; prices and returns
are compared within 0.1% (10 bps).

| Check | Lists |
| :-- | :-- |
| `member_without_bar` | member sessions with no Massive bar (a halt, or no symbol) |
| `permno_gap` | member sessions with no PERMNO |
| `member_without_mktcap` | member sessions with no market cap |
| `crsp_link_without_data` | member sessions linked to a PERMNO CRSP has no row for |
| `permno_switch` | every CRSP record switch inside one security, with its factor (any date) |
| `delisting_gap` | a last Massive bar more than one session before CRSP's last trading day |
| `delisting_without_return` | CRSP delistings with no final value |
| `stopped_without_delisting` | securities whose bars stop with no delisting while a member in their last `horizon_bars + 1` rows |
| `close_vs_crsp`, `open_vs_crsp` | member sessions whose Massive close/open is off CRSP's `dlyclose`/`dlyopen` |
| `adjustment_vs_crsp` | adjusted returns off CRSP's `dlyret` on days neither close is off |
| `distribution_unapplied` | distributions with no priced CRSP day inside the link span |
| `factor_without_distribution` | linked CRSP days whose factor is off 1 by more than 1e-4 with no distribution |
| `ending_type_distribution` | merger/exchange-type distributions applied because the stock still trades |
| `invalid_bars_dropped` | Massive bars dropped as invalid (from the raw bars' manifest) |
| `list_entry_not_in_universe` | S&P list entries whose security isn't in the table |

Each issue is reviewed, one at a time (the `data-issues` skill): fixed by an overrides row
("Identifiers"), or accepted by a row in the tracked `config/universes/accepted.csv`
(`check, security_id, first, last, note`), which drops that issue (same check and security,
dates inside `first`..`last`) from later runs. An accepted row covers one reviewed issue,
never a whole date or check, so a new problem is never hidden by an old acceptance. It
changes nothing in the build.

## Labels

`forward_returns(prices, horizon_bars, delistings=None)` returns
`(timestamp, ticker, fwd_return, label_end)`, joined to snapshots on `(timestamp, ticker)`.
Training passes the universe's `delistings.parquet` when it has one
(`labels.load_delistings`).

- `fwd_return` at bar-axis position `i` is `open[i+1+h] / open[i+1] - 1`: enter at the next
  bar's open, hold `horizon_bars` bars. The backtest uses the same open-to-open convention.
- `label_end` is the timestamp of bar `i+1+h`, when the label is fully known; the
  WalkForwardSplitter purges on it.
- Only positions with `i + 1 + h <=` the last position have labels.
- **Delistings (#3):** a ticker whose exit bar is missing because its last bar `L` falls in
  the window (`i <= L < i+1+h`) is labeled from its final value `close[L] × (1 + delret)`:
  `fwd_return = close[L] × (1 + delret) / open[i+1] - 1`, or `delret` when `L = i`.
- **Missing exit bar of a ticker that still trades** (it has a bar after `i+1+h`: a
  no-trade day, a halt, a data gap): the exit is its last close before the exit bar,
  `fwd_return = close[j] / open[i+1] - 1` with `j` the last bar in `i+1 .. i+h`. That's
  the value held when the exit was due, so the label reads no bar after `i+1+h`, and
  `label_end` is unchanged.
- **Missing entry bar** (an all-day halt on bar `i+1`): the entry is the first open in
  `i+1 .. i+h`, the first price it can be bought at, and the exit stays `open[i+1+h]`, so
  `label_end` is unchanged. With no open there, no row.
- A ticker that stops without a delisting record gives no row; such nodes are left out of
  the loss and IC.
- **Predictions** (`predictions_<model>.parquet`) hold every ranked (`target_mask`) node at
  every date whose label window is complete, with a null `fwd_return` where the node has
  no label; dates in the last `horizon_bars + 1` bars give no rows. Every metric drops the
  null returns (`gnns.eval.metrics.labeled`); the backtest raises if it holds one.
- Raw returns. Excess-over-benchmark returns are a reporting choice in the Evaluator; they
  don't change rankings within a `t`.
- `horizon_bars` is shared config, identical for every construction.

## GraphSnapshot

The only object graph builders emit and the only graph input downstream stages consume.
One snapshot per bar-axis timestamp `t`. Arrays are numpy; the Dataset converts to torch
without casting.

**Rule: everything in a snapshot is known at `t`.** Labels (forward returns) are not part
of it — `gnns.data.labels.forward_returns` supplies them to training and eval.

### Fields

| Field | dtype, shape | Notes |
| :-- | :-- | :-- |
| `timestamp` | tz-aware datetime | bar end, `America/New_York` |
| `node_ids` | `str [N]` | unique; the price dataset's key for equities (ticker, or `security_id` in a membership universe), names for context nodes |
| `node_type` | `int64 [N]` | index into `node_type_names` |
| `node_type_names` | `tuple[str, ...]` | e.g. `("equity", "commodity")` |
| `target_mask` | `bool [N]` | nodes that are scored and ranked |
| `x` | `float32 [N, F]` | node features, column blocks per type (below) |
| `feature_names` | `str [F]` | unique |
| `feature_owner` | `int64 [F]` | node type that owns each column |
| `feature_prescaled` | `bool [F]` | `True` = the builder already scaled this column, so the Dataset leaves it as is; optional, defaults to all `False` |
| `edge_index` | `int64 [2, E]` | row 0 source, row 1 destination; messages flow source → destination |
| `edge_weight` | `float32 [E]` | 1.0 for unweighted edges |
| `edge_type` | `int64 [E]` | index into `edge_type_names` |
| `edge_type_names` | `tuple[str, ...]` | e.g. `("supplies", "exposes")` |
| `edge_attr` | `float32 [E, D]` | named edge columns; `D` may be 0 |
| `edge_attr_names` | `str [D]` | unique |

### Invariants (checked on construction)

- Equity nodes exist at `t`, pass the FeatureEngine's history requirement and, in a
  membership universe, are members at `t` (history counts every bar, including bars from
  before the security joined); a builder may drop more (e.g. the macro builder drops
  equities without enough data for their betas). Context nodes (e.g. macro factors) are
  never targets. All nodes are sorted by `(node_type, node_id)`. Row positions are not
  stable across snapshots; track nodes across time by `node_id`.
- **Column blocks:** `x[i, j] == 0` wherever `feature_owner[j] != node_type[i]`.
- `x`, `edge_weight`, `edge_attr` are finite; `edge_weight >= 0`.
- `edge_index` values are in `[0, N)`; no self-loops (models add their own). A construction
  without edges has `E = 0` on every snapshot (e.g. `features_only`).
- Undirected relations are stored in both directions with equal weight and attributes.
- A snapshot round-trips through a file losslessly. Files saved before `feature_prescaled`
  existed load with it all `False`.

### What reaches the model

`x` and `edge_attr` hold everything a builder computes, including columns meant only for
analysis (e.g. `beta_sign`, `hops_to_commodity`). The Dataset passes the model the
construction's `features` (its graph file's `features.list`) plus any builder-added node
columns listed in `extra_model_features`, and only the edge columns listed in
`model_edge_attrs`. Both lists default to empty, so analysis-only columns reach the model
only when listed explicitly.

The sample's `y` is the training target and `ret` the forward return. They are equal unless
the graph file has a `target:` block, whose `neutralize` columns (snapshot columns, raw) are
taken out of `y`: `y` is then the rank of the forward return among the labeled ranked nodes
at `t`, minus its least-squares fit on those columns' ranks (`dataset.neutral_target`).
Predictions carry both, as `fwd_return` and `target`.

The Dataset scales each model column across the nodes of its owning type at `t`, with the
shared `normalize` setting, except columns marked `feature_prescaled`, which pass through
unchanged. A builder marks a column prescaled when cross-sectional scaling would destroy it:
a value that is the same for every node at `t` (all ties under `rank`), or a column owned by
a node type with one node. It must have scaled the column itself using only data known by
`t`. Prescaled and raw columns can mix in one snapshot under any `normalize` setting.

## Open questions

- Several membership universes: the WRDS cache holds one universe's extracts, so `gnns
  build-universe` builds one at a time so far.
- Data after CRSP's last date (issue #24).

- Whether to rename the `ticker` column to a neutral key name once every universe has
  one (today it holds a `security_id` in membership universes).
- Intraday: whether Massive's `65m` bars align to the 09:30 open; regular-hours filtering.
- Intraday: one missing bar empties a whole volatility window; thin names at `1m` may need
  partial windows (e.g. ≥ 80% of bars present) instead of frequent median fills.
