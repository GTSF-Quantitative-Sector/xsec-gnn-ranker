# gnns.eval

Evaluator (rank IC, quantile returns, top-k returns) and BacktestEngine (portfolio
weights, costs, tearsheet). Backtest decisions and steps: GitHub issue #2.

## Decisions

- Metrics (`metrics.py`) take a predictions table `(timestamp, ticker, score, fwd_return)`
  (plus `target`, the training target) and never see models or graphs. `daily_ic(pred,
  against="target")` scores against the training target: early stopping and permutation
  importance use it; every reported test metric uses `fwd_return`. IC is Spearman per date. Snapshots are `horizon_bars`
  apart, so labels never overlap: the plain `ic_t` is valid and equity curves can
  compound one label per rebalance.
- `ic_summary` reports `mean_ic`, `ic_t` (significance of the mean IC), `icir_annual`
  (mean / std of per-date IC times sqrt(rebalances per year), comparable across horizons),
  `hit_rate`, `n_dates`. `ic_t = icir_annual * sqrt(years of dates)`. Rebalances per year =
  `bars_per_year(bar) / horizon_bars`; `bars_per_year` is the one calendar-aware function.
- Charts (`plots.py`) are matplotlib PNGs, one table per model label so the model and its
  matched baseline share each chart: IC over time, cumulative IC, IC by fold, quantile
  cascade, quantile equity curves, score spread, permutation importance, training curves
  and feature correlation (the full list: README, "Train, evaluate and plot"; portfolio
  charts: backtest below).
- Every `gnns train` run logs to MLflow (`mlflow.db` + `mlruns/`, gitignored): resolved
  config, `git_sha` tag, `manifest_<name>.json` for each dataset it opened (as read at
  open time: `prices` and each builder source), test IC metrics, `<model>_val_ic` (mean over
  folds of the kept epoch's validation IC: the metric to compare and select runs on;
  optimistic, so never reported as performance), training histories and predictions.
  `gnns train` always saves predictions; `gnns sweep` (issue #9) saves them only on its
  final runs, and its stage runs log validation metrics only.
- Producers create a run (`train/run.py:run`, `train/sweep.py:sweep`); consumers take a
  run id, read its artifacts and attach results to it (`report.py`, `backtest_run.py`).
  Producers never call consumers: `cli.py:_after_run` backtests and charts the run a
  command produced (`gnns train`: its run; `gnns sweep`: its final runs only, so
  test-period backtests never drive selection). `gnns report <id>` / `gnns backtest <id>`
  rerun one.
- Choosing and reporting are separate commands (README, "Compare sweeps", "Evaluate a fixed
  configuration"). `compare.py` reads sweeps' validation results only. `evaluate.py` reports
  the test periods of a fixed configuration: seeds averaged by rank (`metrics.seed_average`),
  single-feature rankings (`eval.factors`) and the test dates no fold validated on
  (`metrics.outside`), all through the same `tables`. Both refuse runs on different dataset
  builds (manifest sha256).
- These report numbers, never verdicts: an experiment's pass thresholds live in its issue,
  fixed before its results.
- `metrics.quantile_summary`'s spread always takes the top and bottom 10% of names (2 of 20
  quantiles, 1 of 10 or 11), so it means the same at any `eval.quantiles`.
- `metrics.paired_folds` is the one paired test: one value per fold, seeds averaged first.
- `report.py` downloads the run's artifacts, calls `make_charts`, and logs the PNGs to
  the same run, using the run's own saved config so charts match its training settings.
- Permutation importance (`importance.py`) is computed inside `gnns train` and on
  `gnns sweep`'s final runs, per fold on validation dates, while the trained model is in
  memory (weights are not saved).
  Scrambles stay within each date and node type; "edges" rewires who links to whom, and is
  left out for a construction without edges.
  Logged as `<model>_imp_<input>` and `importance.json`. Validation dates also chose the
  kept epoch, so like `val_ic` it is somewhat optimistic; it shows reliance, while the
  ablation (issue #10) decides what to keep.
- `gnns report` also computes the feature correlation chart from the price data (search
  period only, within-date rank correlation of the construction's `features.list`).
- The predictions table is the hand-off to the BacktestEngine, which never touches
  models or graphs.

## Backtest decisions

- Terms: horizon (`horizon_bars`) = a length; rebalance = a snapshot date where the
  portfolio is set and held one horizon until the next (snapshots are `horizon_bars`
  apart), so each rebalance's return is one label. "Period" is reserved for a fold's
  train/val/test periods and the search / held-out periods; the backtest never uses it. The per-year chart is grouped by rebalance date and shows each
  year's count (n): a fold starting in late December gives a one-rebalance stub year
  wherever the boundary is put, so it is shown, not hidden.
- `backtest.py` (engine, pure functions) and `backtest_run.py` (MLflow I/O, charts).
  Top-k equal weight, fully rebalanced at every rebalance; turnover = sum |target - drifted| (first
  rebalance buys from cash). Linear costs at every level in `cost_bps` (0 = gross);
  metrics keyed `<model>_<metric>_<bps>bps`. Gross return equals `metrics.top_k_returns`
  (tested), which is kept for that reconciliation.
- Hold buffer (`exit_rank`): the same predictions give a second portfolio, labelled
  `<model>_buffered` in metric names, tables and charts; the plain one is unchanged.
  `portfolios` returns both. A held name that is no longer scored is sold. It never takes
  part in selection.
- `ir_t` = IR x sqrt(years) and `ir_p_one_sided` use a normal approximation (hundreds of
  rebalances). The `_vs_universe` metrics compare net returns with the equal-weight mean of
  every scored name before costs: stock picking apart from the benchmark's cap weighting.
- A graph file's `backtest:` and `eval:` blocks override config.yaml's key by key
  (`config.load_config`); the resolved values are what a run logs.
- Benchmark (SPY) and risk-free (BIL, a T-bill ETF in `benchmarks`) returns come from
  `labels.forward_returns` over the run's horizon, so they cover the same open-to-open
  windows as the portfolio. They are read with `store.open`, and its manifest is logged
  as `backtest/manifest_benchmarks.json`. Sharpe is over BIL, IR over SPY. Drawdown length is in
  trading days (`metrics.TRADING_DAYS`, the one year length `bars_per_year` also uses),
  comparable across horizons.
- The run's saved config gives `horizon_bars` and `data.bar`; the current `backtest:`
  block gives the portfolio rules, so old runs can be re-costed. Settings are logged as
  `backtest.*` tags and `backtest/backtest.yaml`; per-rebalance tables
  (`backtest/rebalances_<model>.parquet`) allow hand checks.
- A held name with a null `fwd_return` raises (no fill, no skip, no config key). It
  cannot fire while predictions hold only labeled rows; trailing dates without labels
  must never reach predictions (issue #3).

## Open questions

- With fewer nodes than `eval.quantiles`, some quantiles are empty on those dates (e.g.
  Q6/Q11 before XLRE/XLC exist). Fine for a preview; revisit for the real universes.
- A richer interactive results viewer could be a separate project or extension later.
- Delisted names have no label, so they can never be selected: look-ahead in the
  backtest and IC on a real universe. Fix is upstream (issue #3).
- Shrinking `cost_bps` or removing `exit_rank` leaves the old metrics on a rerun run (MLflow
  cannot delete metrics); the `backtest.*` tags are the current settings.
- Later options: rank-, volatility- or size-based weights (need a
  point-in-time input besides predictions), liquidity-aware costs, a yield-based
  risk-free series instead of BIL.
