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
- `neighbor_momentum` (`stats.neighbor_momentum`): node columns `nbr_mom_<k>`, the
  neighbors' k-bar return weighted by signed pcorr over the sum of |pcorr| ("network
  momentum", Pu et al. 2023). They give the graph's signal to a model without edges: the
  `mlp` with them minus the `mlp` without them measures the graph's signal, and the GNN's
  lift over the `mlp` with them measures what message passing adds beyond it.
- `persist_windows` / `persist_min` / `persist_step`: keep an edge only if it is nonzero in
  enough of the last windows (each ends by `t`, so no look-ahead); network momentum and
  edges use the filtered graph. Each earlier window is estimated on its own date's node
  set, as that date's snapshot was, so its solve is a cache hit even after membership
  changes (on today's nodes it would miss whenever one joined or left). A pair is judged
  only on windows where both were nodes, so a new member keeps today's edges. On ETFs,
  windows 20 bars apart moved `gatv2` from -0.016 to +0.003 test IC, positive in all 3
  seeds (`docs/graphs/glasso_corr.md`).
- `peer_deviation`: columns `peer_dev_<k>`, the node's own k-bar return minus
  `neighbor_momentum`'s weighted neighbor return (same weights, same median fill). It
  exists because GATv2 cannot subtract: its output is a non-negative weighted average of
  a node and its neighbors. On 96 large caps (local Yahoo data, `docs/graphs/glasso_corr.md`)
  the 1-day version had a rank IC of -0.016 (t -3.65) with no training, against -0.008
  for the own return alone and for random neighbors.
- `centrality` (`stats.centrality`): columns `cent_degree`, `cent_strength`,
  `cent_eigenvector` from the kept edges. Beware slow-moving columns on a small universe:
  on ETFs eigenvector centrality is 62% fixed per ETF and acts as a cyclical-vs-defensive
  label, which lifted test IC by about 0.03; degree alone gave nothing. Test such columns
  against a sector control before reading them as network signal: on ETFs each ETF's
  running mean of the column carried all of its IC, and market beta accounted for only a
  third of it (`docs/graphs/glasso_corr.md`).
- `random_edges` (and `lead_lag`'s `random_candidates`): the falsification control.
  Degree-preserving double edge swaps (`stats.rewire_edges`), values moving with their
  edge slot, seeded by the date (`stats.date_rng`), so the same draw in every run and no
  look-ahead. Graph lift counts only if the real graph beats this run, not just the `mlp`.
- `signed_edges`: edge type 0 `positive`, 1 `negative` by the sign of pcorr, for `rgatv2`.
  The other way to show the model the sign is `model_edge_attrs: [pcorr]` with `gatv2`.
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
  market factor, equal betas and independent noise. A stock-like recheck (200 names, betas
  N(1, 0.3), 11 sector factors with their own loadings, daily vols market 1%, sector 0.6%,
  idiosyncratic 1.5%, a planted pair with correlation about 0.28, alpha 0.2, 6 draws;
  median rank of the pair among 19,900, none / leave-one-out / true market): same sector,
  60 returns: 127, 264, 191; 120 returns: 1, 2, 1 (the top pair in 4, 3, 3 of 6 draws).
  Different sectors, 60 returns: 1103, 1248, 1269; 120 returns: 90, 76, 62. So `none`
  holds up with unequal betas and sector factors. At 60 returns no method finds such a
  pair reliably among 200 names; at 120 they mostly do. Real stocks have more structure;
  the stock sweep still decides. A run of this test before the solver fix below
  showed `none` failing at 50 names: that was the old alpha fallback emptying the graph.
- **Solver (`stats.glasso_precision`).** With fewer nodes than returns (the ETFs), sklearn's
  coordinate descent goes first: its defaults (100 iterations, `enet_tol` 1e-4) failed on a
  third of ETF windows (returns correlate around 0.6); 1,000 iterations and 1e-6 fail on 2
  of about 3,300. With as many nodes as returns or more (S&P 500 windows) the correlation
  matrix is singular: on synthetic stock-like returns at 500 names and 60 returns,
  coordinate descent failed at alpha 0.1, 0.2 and 0.3, sometimes only after all its
  iterations (minutes). There, and wherever coordinate descent fails, `glasso_admm` solves
  the same problem at the same alpha; where both converge they give the same zeros
  (tested at 12 to 500 names). The old fallback doubled alpha instead, which at 500 names
  turned 0.1 and 0.2 into 0.4 and 0.3 into 1, an empty graph. A solve that does not
  converge logs a warning.
- **Cache (`cache.py`).** Every solve is cached in `.cache/glasso/`, keyed by the exact
  input matrix, alpha, the number of returns and the solver versions, so a hit is exact.
  Repeated `gnns train` runs, sweep combinations with the same estimate settings and the
  lead-lag builder (same estimate) reuse it. `tests/conftest.py` points it at a temp dir.
- `alpha` binds weakly on highly correlated data. On ETFs with `market: none`, each node has
  about 5 to 6 of 10 possible neighbors at 0.1, 0.3 and 0.5, and the edge count is not
  monotone in alpha within a year. These are real values, not rounding: 2 to 3% of nonzero
  entries are below 0.01 at those alphas. Tune `alpha` on the stock universe; 60 bars of
  pure noise on 200 names still gives 2,100 edges at 0.2, so it will need to be larger there.
- Speed: 818 snapshots on 11 nodes build in about 12 seconds. Synthetic stock-like returns
  (2 threads, idle priority on a shared machine, so wall times are inflated): 0.1 s per
  solve at 100 names, 1 to 4 s at 250, and at 500 names with 60 returns 9 to 19 s where
  coordinate descent converged and 19 to 75 s by ADMM (before over-relaxation, which
  cuts its iterations by about 40%); 4 to 17 s with ADMM first at alpha 0.2 to 0.6, where
  coordinate descent first had taken over 15 minutes at 0.6. Neighbors per node at 500
  names: 26 to 4 from alpha 0.2 to 0.6 with 60 returns (flat up to 0.4), 26 to 6 from 0.2
  to 0.5 with 120. Splitting into connected blocks of |corr| > alpha (exact) does not
  help: at alpha <= 0.3 the whole universe is one block. sklearn 1.9 has no warm start.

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
  requires `extra_model_features` to end with exactly the sequence columns (before them
  only `ll_signal` and `ll_lag`, which need `lead_lag_signal`) and every model spec with
  `seq_bars` or `channels` to match `params`, before any data is loaded.
- `lead_lag_signal`: the statistical baseline for the learned model, on the same
  candidates. Per edge, the lag with the largest |lagged cross-correlation| over the
  window; the follower's `ll_signal` is its leaders' moves since that lag weighted by those
  correlations, so a negative lead counts against. Same idea as `leadlag`'s attention, with
  fixed statistics in place of learned ones.

## Open questions

- Snapshots are built in memory at the start of each run. Graphical lasso solves, the slow
  part on a large universe, are cached (`cache.py`); the rest of a build (pivots,
  features) is not. If another builder gets slow, cache its expensive step the same way
  (content-addressed, so hits are exact), or cache whole snapshots keyed by (builder
  config, dataset manifest sha256, code version): the schema round-trips through a file
  losslessly, so that needs no schema change.
