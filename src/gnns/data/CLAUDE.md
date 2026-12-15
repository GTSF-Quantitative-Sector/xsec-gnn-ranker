# gnns.data

Universe (point-in-time tradeable set + entity resolution), FeatureEngine
(node-feature computation), and the GraphSnapshot schema (the locked interface every
graph builder must emit). This layer reads machine settings.

Every loader here outputs a `timestamp` column meaning when each row became known
(`docs/CONTRACTS.md`, "Point-in-time inputs"), and has a look-ahead test. Prices (bar end)
and features (computed at `t` from bars `<= t`) already comply.

Every dataset is a folder with one Parquet file and a `manifest.json` carrying the core
fields (`docs/CONTRACTS.md`, "manifest.json"). Every read goes through `store.open` (or
`store.load` for prices), which returns the manifest the caller logs. A source loader
calls `store.open`, then adds only its own checks. A source the pipeline builds has a
fetch function registered by `kind` in `build.SOURCES`: it fetches and validates, never
writes, and gets the graph universe's bar axis to report alignment in its manifest (the
macro source's `carried_forward`); `build()` writes every universe and source only after all of them validate.

## Universe decisions (issue #1)

- Universes are `config/universes/<name>.yaml` with a `kind` (`universes.spec`): `list`
  (fixed tickers) or `membership`. `sp500` is the central equity universe; every
  construction's tradeable nodes are it or a subset of it.
- `wrds.py` is the only module that connects to WRDS (`gnns fetch-wrds`, Duo); it caches
  raw extracts under `<data_root>/wrds/`. Everything else reads the cache.
- Sources: Datastream for membership and identifiers; CRSP for PERMNO links, every
  adjustment factor, delisting returns and market cap; Massive for the bars only (raw,
  `adjusted=false`). The data ends at CRSP's last date (#24 extends it).
- Date range: `data.start` is the first evaluated date. Every build and the WRDS fetch
  start a warm-up earlier (`window.py`: the longest `min_history_bars` across the graph
  files and the longest adv window, at 1.5 calendar days per bar). The warm-up is
  derived, never configured.
- `universe.py` (`gnns build-universe`): `fetch_bars` (network) then `assemble` (pure,
  fixtures). Steps: identifier table (`security_master.py`, in memory, never stored) ->
  one Massive symbol per session (`assign_symbols`: continuity decides ticker handovers; a
  delisted security's last ticker runs to its last CRSP day when Datastream ends it up to
  7 days early) -> raw bars, cut at a delisted security's last CRSP trading day ->
  membership (`membership.py`: month-end lists, placeholders dropped, every share class)
  -> the universe table (every trading session with `member`, ids with a one-row PERMNO
  bridge, dollar volume, adv, company mktcap carried over sessions without a bar) ->
  delistings (final value = CRSP's last price × (1 + delret), as a return from the last
  Massive close).
- `adjustment.py` (`gnns build-data`): raw bars × CRSP's whole-day factor on the first
  priced CRSP day on or after each distribution's ex-date inside the PERMNO's link span,
  and a factor at each CRSP record switch that makes the return across it the old
  record's delisting return -> prices. No network.
- `checks.py` (`gnns check-data`): every data check in one place, one output file
  (`<data_root>/<universe>/checks.csv`); the builds write no reports. Issues end in
  reviewed rows: a fix in `overrides.csv`, or one row per issue in `accepted.csv`, researched with the `data-issues`
  skill. New data problems get a uniform rule in the build plus a check here, never a new
  report file or a build-time special case.
- `restrict.py`: filters a construction applies to the universe table (`universe_filters`
  in its graph file). The table keeps everything; selection never happens in the build.
- `security_id` = Datastream infocode, stored in `ticker` (prices) / `security_id`
  (universe table). Code translates identifiers through the universe table (or, in the
  build, the identifier table) on the date in question, never by joining raw tickers.
- Fixes are data, never code: `config/universes/overrides.csv`, each row with a note.
  The `data-issues` skill (`.claude/skills/`) is the procedure for proposing rows.
- The universe modules are meant to move to their own package later (reused across
  projects): keep `security_master`, `membership`, `restrict` free of gnns-specific
  imports, and pass paths and specs in explicitly.
- WRDS AI rules: Datastream (LSEG) rows may be inspected. CRSP data stays aggregate-only in
  an agent's context, except in data-issue review, where the owner allows the agent what
  an issue needs. Override notes are committed: they never quote CRSP values.

## FeatureEngine decisions

- Computes equity node features for the whole price history at once, returning one long
  table `(timestamp, ticker, <feature columns>)`; builders filter it to their `t`.
  Features of construction-specific node types (commodities, macro, events) belong to
  the builder, not here.
- There is no shared feature set: each construction chooses its own in
  `config/graphs/<name>.yaml` under `features:` (`min_history_bars` + `list`). The feature
  functions are shared: a plain dict registry maps each `name` to one function, so a
  feature is computed identically wherever it is used. Columns are named from the entry
  (e.g. `momentum_20`).
- Windows count positions on the bar axis: each ticker is spread onto the full axis
  first, with missing bars as nulls.
- `momentum` takes an optional `skip`. `high_distance` and `max_return` skip missing bars
  inside their window (a maximum over the bars that exist); `volatility` and `momentum` are
  null when a bar they need is missing. The technical indicators also skip missing bars, but
  need at least half their window.
- The technical indicators read `high`, `low` and `volume` besides `close`. `macd_histogram`
  and `ma_ratio` take `fast`/`slow` instead of `bars`; `features.longest_window` is the one
  place that turns an entry into the bars it needs.
- A ticker is eligible at `t` once it has at least `min_history_bars` bar-axis positions
  before `t` (per construction; must be at least the longest feature window).
- After that, a missing value is filled with that feature's cross-sectional median at
  `t`, and fill counts are logged. Add per-feature "was filled" indicator columns only if
  the logged counts turn out large.
- Outputs raw values. Cross-sectional normalization is the Dataset's job
  (`src/gnns/train/CLAUDE.md`).

## Open questions

- One non-member security has Massive bars and a PERMNO link but no CRSP rows for about
  four years (2015–2019), so it has no market cap then. It doesn't affect evaluation
  (never a member then; checks cover members only). A general rule for rows linked to a
  PERMNO CRSP doesn't price is for a future design.
