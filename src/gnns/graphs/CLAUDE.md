# gnns.graphs

The GraphBuilder abstract base class and all concrete builders. Every builder returns a
GraphSnapshot (`src/gnns/data/snapshot.py`). First implementation is a dummy sector-ETF
correlation builder that exercises the pipeline end to end.

## Decisions

- Builders implement `build_at(t, inputs)` and declare a lookback (in bars, or `None`) per
  input. The base class slices every input to its window ending at `t` (rule in
  `docs/CONTRACTS.md`, "Point-in-time inputs"), so a builder never sees rows after `t`.
- Builders never slice data themselves. A construction-specific source (commodity
  prices, BEA tables, filings, news) gets a loader in `gnns.data` that calls `store.open`
  and sets the known-at `timestamp`, with its own look-ahead test, and is then passed in
  like prices and features.
- **Builder hooks** (classmethods on `GraphBuilder`, no-ops by default), so shared code
  never names a builder (no `if graph["builder"] == ...` in `build.py`):
  - `check_config(cfg)` raises if the resolved config can't work with the construction.
    `build_snapshots` calls it right after the unknown-builder check, before any data is
    loaded, so it sees config values only.
  - `load_sources(root, sources) -> {name: (frame, manifest)}` loads the graph file's
    `sources:` by calling the `gnns.data` loaders. Each frame becomes an input named
    `name` (`prices` and `features` are reserved). Each manifest is returned by
    `build_snapshots` and logged by the run as `manifest_<name>.json`.
- A builder marks node columns it already scaled with `feature_prescaled` (one flag per
  column; `docs/CONTRACTS.md`, "What reaches the model"), e.g. a macro value copied onto
  every stock, which ranking would erase. It does that scaling itself from data known by
  `t`; every other column goes through the shared `normalize`.
- `build_snapshots` drops snapshots with no target node, logging the count and the first
  and last dropped date, and raises if none remain. Return an empty snapshot only during
  warm-up or when the builder's inputs are genuinely unavailable at `t`: a dropped date
  leaves a gap in the `horizon_bars` grid, which the backtest skips rather than counting
  as cash.
- Which timestamps are built is the run's choice, not the builder's: one snapshot every
  `horizon_bars` in `config/config.yaml`, shared by every construction.
- Each construction has `config/graphs/<name>.yaml` (builder, universe, `params`, its own
  node `features`, `sources`) and `docs/graphs/<name>.md` (template:
  `docs/graphs/sector_etf_corr.md`), plus a row in the README's constructions table. Constructions share no features; config holds values,
  builder code declares structure (inputs, lookbacks). Shared across constructions:
  labels and snapshot spacing (`horizon_bars`), walk-forward and held-out settings.
- New builders are registered in `BUILDERS` in `build.py`; `params` become keyword
  arguments of the builder's `__init__`.
- `build_snapshots` checks the graph's `features.min_history_bars` covers the builder's
  price window.
- Use `stats.pairwise_corr` (vectorized, gap-aware) rather than per-pair loops.
- The sector-ETF builder is fully connected. Real builders on large universes must
  sparsify (graphical lasso, top-k): 1,500 fully connected nodes is ~2.25M edges/snapshot.

## Graphical lasso builder (`residual_glasso`, `glasso.py`)

- The math is plain numpy in `stats.py` (`residualize`, `leave_one_out_mean`,
  `glasso_partial_corr`), so the Phase 2 lead-lag builder can call the same functions.
- Input to graphical lasso is a correlation matrix, so `alpha` does not depend on volatility.
- `edge_weight = |pcorr|`; `edge_attr` holds signed `pcorr` and `corr` for analysis. Only
  edge weight reaches the model unless `model_edge_attrs` lists them.
- **`market: none` is the default.** Partial correlation conditions each pair on every
  other node, and together they span the market, so no market series is needed. Planted
  pair, 60 bars, alpha 0.05; how often the pair beats the strongest false edge (none /
  leave-one-out mean / true market), pair factor at full strength, then half:
  N=5, 20 draws: 20, 0, 20 and 16, 0, 20. N=11, 20 draws: 20, 11, 20 and 16, 0, 18.
  N=50, 10 draws: 10, 10, 10 and 8, 4, 7.
  A leave-one-out mean of a few names contains their shared factor, so it hides their edge
  and creates false ones (mostly negative: on the 11 ETFs, 77% of edges are negative with
  `universe_mean`, 5% with `none`). It stays as a variant. A true market series (SPY through
  `load_sources`) was ahead of `none` only on small, weak-signal draws. The test has one
  market factor, equal betas and independent noise; recheck on the stock universe, where
  betas differ and sectors add factors. A run of this test before the solver fix below
  showed `none` failing at 50 names: that was the alpha fallback emptying the graph.
- **Solver settings matter.** sklearn's defaults (100 iterations, `enet_tol` 1e-4) failed to
  converge on about a third of ETF windows, whose returns correlate around 0.6; the alpha
  fallback then often reached 1, an empty graph. 1,000 iterations with `enet_tol` 1e-6
  converged on all but 2 of about 3,300 snapshots. A fallback logs a warning: if many
  appear on a new universe, fix the solver settings rather than accepting the larger alpha.
- `alpha` binds weakly on highly correlated data. On ETFs with `market: none`, each node has
  about 5 to 6 of 10 possible neighbors at 0.1, 0.3 and 0.5, and the edge count is not
  monotone in alpha within a year. These are real values, not rounding: 2 to 3% of nonzero
  entries are below 0.01 at those alphas. Tune `alpha` on the stock universe; 60 bars of
  pure noise on 200 names still gives 2,100 edges at 0.2, so it will need to be larger there.
- Speed: 818 snapshots on 11 nodes build in about 12 seconds. At 50 names one fit takes
  about 1 second (2 threads, idle priority on a busy machine). Graphical lasso cost grows
  roughly with the cube of the node count, so time 500 names before the stock-universe run;
  if it is slow, consider a larger alpha, splitting the problem into the connected blocks
  of |corr| > alpha (exact for graphical lasso), or the snapshot cache below.

## Lead-lag builder (`lead_lag`, `leadlag.py`)

- Phase 2. Edges are candidate leaders, directed leader -> follower (`edge_index[0]` is
  the leader): each node's `top_n` largest nonzero |pcorr| from Phase 1's estimate. The
  builder calls `glasso.check_params`, `price_panel` and `window_partial_corr`, so it needs
  no exported neighbor table, and with `top_n` >= N - 1 its pairs are exactly
  `glasso_corr`'s edges (tested). Short lists are not filled from plain correlation.
- Node columns: the static features, then `<channel>_<k>` (`sequence_columns`), channel
  by channel, `k = 0` the bar ending at `t`. Not prescaled: ranked across nodes bar by bar.
  Gaps get the bar's cross-sectional median, the FeatureEngine's rule. `volume` is log
  volume minus the node's own window mean, so its rank is not a size rank.
- The price lookback is `max(window_bars, seq_bars) + 1`; graphical lasso still sees only
  its last `window_bars` returns (tested with `seq_bars` > `window_bars`).
- Sequence models read the last `channels x seq_bars` model columns, so `check_config`
  requires `extra_model_features` to be exactly the sequence columns and every model spec
  with `seq_bars` or `channels` to match `params`, before any data is loaded.

## Open questions

- Snapshots are built in memory at the start of each run; there is no disk cache. When a
  builder gets slow (e.g. graphical lasso on a large universe), consider caching
  snapshots to disk keyed by (builder config, dataset manifest sha256, code version).
  The snapshot schema is required to round-trip through a file losslessly, so a cache
  needs no schema change.
