# macro_sensitivity

Config: [`config/graphs/macro_sensitivity.yaml`](../../config/graphs/macro_sensitivity.yaml).
Builder: `macro_sensitivity` ([`src/gnns/graphs/macro.py`](../../src/gnns/graphs/macro.py));
macro dataset build and loader: [`src/gnns/data/macro.py`](../../src/gnns/data/macro.py).
Select it locally with `graph: macro_sensitivity` in `config/machine.yaml`, then use the
shared commands in the README; `gnns build-data` then also builds the macro dataset.
Shared labels, horizon, folds, holdout and `normalize` settings are unchanged.

## Hypothesis

Statistically estimated macro sensitivities (rolling ridge betas of each ETF on rates,
credit, volatility, oil and gold) add predictive information about cross-sectional
returns, and a graph model connecting macro context nodes to equities uses that
information better than a non-graph model given the same inputs. This tests graph lift
beyond the supplied macro inputs, not beta signal versus a price-only model.

## Nodes, edges, features

- **Nodes:** eligible equities (targets) plus five context-only macro nodes
  (`macro:<factor>`), never scored. Eligible equities have the configured equity feature
  history and enough complete return/macro observations for the joint ridge fit. Context
  identity is explicit, independent of node order. All nodes are sorted by
  `(node_type, node_id)`.
- **Edges:** directed macro → equity, one per factor per equity, edge type = factor.
  Nonnegative `edge_weight` carries absolute beta; the edge attribute `beta` carries the
  configured signed or magnitude value. GATv2 uses those as attention attributes, not
  fixed multiplicative message weights. `edge_mode: constant` replaces both channels with
  that snapshot's mean |edge| under the active `beta_scale` (one value per date, from that
  date's real edges, so the control has the real edges' scale and no per-edge
  information); `shuffled` permutes whole equity exposure vectors with a deterministic
  date-local seed. Node exposure features stay unchanged in these topology controls.
  Before #22 `constant` set every edge to 1.0, about 470x the mean raw edge; runs made
  with that are labeled "constant (1.0, old)". Factor-specific
  edge types are metadata: the generic GATv2 does not dispatch relation-specific
  parameters, and it retains the shared model's self-loops. This differs from the pilot's
  factor-specific encoders and bipartite residual architecture, and is a new experiment
  specification.
- **Regression:** returns and macro changes use the shared bar axis. Every factor is a
  price series ("Data decisions" below), so every macro change is its fractional return;
  `invert_factors` (rates) use minus that return. Ridge uses trailing factor-standardized
  changes and centered equity returns. `lag_bars` adds a further lag after the bar-end
  availability; it does not infer release timing. A complete window of bar positions is
  required; the fit uses the window's complete rows (equity return and all five changes).
  The only minimums are structural, in code: more complete rows than the five factors,
  and nonzero spread in every factor (a series carried through a whole window has none).
  Every search-fold window on the current data has at least 241 of 252 complete rows.
  Missing equity prices are not filled; eligibility is per asset.
- **Equity features:** the graph file's `features.list`, plus equity-owned columns
  containing macro state (`macro_level_*` for `level_factors` only, `macro_change_*` for
  all five), signed betas (`beta_*`), magnitudes (`magnitude_*`) and beta/change
  interactions (`interaction_*`). Both GATv2 and the MLP baseline receive them
  (`extra_model_features`), so the MLP sees the economic information available through
  graph context, even though it ignores edges.
- **Macro node features:** `context_level` (0 on factors outside `level_factors`),
  `context_change` and a one-hot `factor_*` identity; zero on equities.
- **Scaling:** macro levels are centered/scaled on trailing available history, macro
  changes divided by trailing change standard deviations, and betas expressed per trailing
  one-SD factor move, using only history available at the snapshot's lagged endpoint. The
  builder marks the columns it scaled itself `feature_prescaled` (macro level, change,
  interaction, context and factor identity), so the shared `normalize` leaves them as is
  and still ranks equity features, betas and magnitudes across equities.
- **Beta units (`beta_scale`):** a beta is a return per one-SD factor move, about
  0.001-0.01 (median |beta| 0.0006-0.0038 by factor on the real snapshots), so where it
  reaches the model unranked it is ~100-1000x smaller than every other input, which sits
  in about [-1, 1]. `raw` (the builder's default) keeps those units; `percent` multiplies
  beta by 100 in `edge_weight`, the edge attribute `beta` and `interaction_*` (medians
  0.06-0.38, 99th percentiles up to 1.6). The information is identical: ranked `beta_*` /
  `magnitude_*` node columns ignore a positive constant and are unchanged, so any change in
  results is due to scale alone. The graph file uses `percent`: at `raw`, `edges` and
  `interaction_*` had permutation importance ≈ 0 for both models (#22).

## Data decisions

The pilot used FRED series and a Yahoo GLD download, with an assumed five-session release
lag. This construction uses Massive series on the team's current plan instead, so every
input comes from one vendor, is a closing price known at the 16:00 ET bar end (never
revised, no assumed lag), and exists at any bar size, including the minute bars planned in
#7. The pilot's results are therefore not directly comparable. Decided in #16; pre-study
numbers are 2009-2026 daily data.

| Factor | Pilot | Here | Why |
| :-- | :-- | :-- | :-- |
| rates | FRED `DGS10` (10y yield) | IEF (7-10y Treasuries), inverted | IEF's daily return tracks the 10y yield change (correlation 0.96, duration ≈ 7.4y). Minus its return keeps "yields up" positive, as with the yield. Massive's own daily 10y yield is the same number as `DGS10`, but has a date and no time (an assumed availability time) and no intraday version. |
| credit | FRED `BAMLH0A0HYM2` (ICE high-yield spread) | HYG (high-yield corporates) | FRED only serves about 3 years of the ICE spread (licensing), which left no pre-2024 training history; HYG starts 2007. HYG alone, not a ratio to Treasuries: its rate sensitivity is about zero (slope on IEI 0.01, sign flipping by regime), so HYG/IEI added rate exposure (correlation with IEF −0.41 vs −0.04). The joint ridge already holds the rates factor fixed. |
| vix | FRED `VIXCLS` | VXX (short-term VIX futures), joined across its 2019 note change | Spot VIX needs a paid Massive Indices tier. Daily VXX returns correlate 0.89 with VIX % changes (0.93 on days VIX moves over 10%); the builder's betas agree closely (`beta_vix` correlation 0.90, same sign 99.9%, median per-date rank agreement across ETFs 0.95). VXX moves about half as much as VIX; per-window scaling removes that. |
| oil | FRED `DCOILBRENTEU` (Brent spot) | BNO (Brent futures) | Massive has no spot crude. BNO matches the pilot's Brent; USO (WTI) lost 63% vs BNO's 33% in spring 2020 when front-month WTI went negative. BNO starts 2010-06-02. |
| gold | GLD (Yahoo) | GLD (Massive) | Same series. |

- **Levels dropped for rates, credit and vix** (`level_factors: [oil, gold]`). VXX loses
  value steadily to the futures roll (its trailing z-scored price is below zero on 88% of
  days, vs 64% for VIX), and IEF and HYG are total-return prices that trend. Their price
  levels say nothing about whether yields, spreads or volatility are high, so none of
  their levels reaches the model (no synthetic stand-in, which would look like a level
  without being one). Their changes, betas and interactions are kept. Oil and gold keep
  their price levels, as in the pilot.
- **The VXX join** (`sources.macro.series.vix.stitch`): the original VXX note matured on
  2019-01-29 and its replacement traded as VXXB until it took the VXX name on 2019-05-02,
  leaving 64 trading days with no VXX bar. Unfilled, that gap removed every beta from
  2019-04-17 to 2020-02-10. The series uses old VXX through 2019-01-29, VXXB through
  2019-05-01 (liquid by then, 0.93 correlation with VIX), and new VXX after. Each switch
  is joined on returns: VXXB's own return from its 2019-01-29 bar; for the rename, the
  return between VXXB's and VXX's unadjusted closes (+0.15%). VXXB is not used earlier:
  in 2018 it traded only 10-200 times a day and its closes were stale. `gnns build-data`
  refuses a switch-day return above 25%.
- Alternatives worth testing on daily data, recorded under "Future experiments" in
  [docs/RESEARCH_PROTOCOL.md](../RESEARCH_PROTOCOL.md): Cboe's official daily VIX history
  instead of VXX (also gives a true volatility level), and Massive's 10y yield instead of
  IEF.

## Datasets needed

- `sector_etfs` prices and `benchmarks` (`gnns build-data`).
- **Macro dataset** `<data_root>/macro/` (`sources.macro.path`): built by `gnns build-data`
  while this graph is selected (`sources.macro.kind: macro`), from the tickers in
  `sources.macro.series`, over the same `data.start`/`data.end` as prices. Each ticker's
  daily bars are split- and dividend-adjusted like prices; the build fails without writing
  anything if a series is missing a factor, has a non-positive or non-finite value, or a
  join is broken (see `gnns.data.macro.fetch_macro`).

  `macro.parquet` has exactly `timestamp` (tz-aware, the 16:00 ET bar end), `factor`,
  `value`. Factors are `rates`, `credit`, `vix`, `oil`, `gold`; `value` is the adjusted
  close (for vix, the joined series in the price units of the first note in the build
  range; a `data.start` after a switch skips the notes that ended before it). Each row is an
  event updating that factor's latest known state; `timestamp` is its availability time.
  Events between bars enter at the next bar. A universe bar with no new event for a factor
  carries that factor's latest value forward, however old (a carried bar's change is zero
  and the next event's change holds the whole move). No initial values are backward
  filled. Duplicate timestamp/factor rows are rejected.

  Besides the core fields, the manifest records `source` (the tickers),
  `availability_method`, `known_at_verified: true`, `units` (every factor `price`),
  `series` (the config used, including the join dates), `coverage` (first and last date per
  factor), `carried_forward`, `bar`, `start` and `end`. `carried_forward` is the log of
  every carried value: per factor, the universe bars after its first event with no event
  of their own (the bars the builder carries forward), as `bars` (count), `longest_run`
  and `runs` (`[first date, last date, bars]` per stretch of consecutive carried bars).
  `gnns build-data` prints one line per factor with any. On the current data only oil has
  them: 27 bars from 2010-08-03 to 2010-11-30, BNO's first months, longest run 5. `load_macro` refuses a dataset whose manifest lacks
  `source` or `availability_method`, does not say `known_at_verified: true`, or has other
  units: rebuild it with `gnns build-data`. The rest is provenance, logged with each run
  as part of the whole manifest (`manifest_macro.json`).

## Params

Sections of the graph file and what `gnns sweep` does with each:
`docs/RESEARCH_PROTOCOL.md`, "Settings: tuned vs fixed". The sweep accepts any of these
params in `model_grid`; the Sweep column says which are tuning choices.

| Param | Meaning | Sweep |
| :-- | :-- | :-- |
| `window_bars` | returns per ridge regression window (the fit uses its complete rows) | tunable; also sets `min_history_bars` (more history, fewer folds) |
| `ridge` | ridge penalty | tunable |
| `lag_bars` | additional bar lag after bar-end availability | keep out: robustness check, and it moves the folds |
| `edge_mode` | `magnitude`, `signed`, `constant` or `shuffled` | `magnitude` vs `signed` only; `constant` and `shuffled` are placebo controls, run on purpose |
| `beta_scale` | `raw` or `percent` (x100): units of beta in edges and `interaction_*` ("Beta units") | keep out: a design arm, run on purpose |
| `seed` | seed for `shuffled` | keep out: not a setting |
| `invert_factors` | factors whose change is minus their return (`[rates]`) | keep out: part of the factor definition |
| `level_factors` | factors that get `macro_level_*` and a nonzero `context_level` (`[oil, gold]`) | keep out: part of the factor definition |

## Limitations

- BNO starts 2010-06-02, so snapshots before about 2011-06 fit oil on fewer than 252 rows
  (the first is 2011-01-06). They fall before the first fold's training period
  (2011-06-08 on), so no fold uses them.
- VXX understates the size of the most extreme volatility days (futures move less than
  spot VIX in a spike), and as an exchange-traded note its price can diverge from the
  futures it tracks when the issuer limits creation.
- The prior pilot already evaluated 2025, inside the team's 2024-onward holdout; disclose
  that overlap when agreeing final confirmation dates.
- If snapshots begin too late, the splitter rejects the absence of a complete search fold.
  Do not shorten folds or move the holdout boundary to make a run fit.

## Status

Integrated into the shared pipeline, with the macro dataset built by `gnns build-data`.
The temporal GATv2+GRU model is not yet migrated. No final holdout evaluation.

**First real-data experiments (#22): null result for the graph.** Full write-up, tables and
run ids: [real-data experiments](../research/macro-sensitivity/real-data-experiments.md).
On the 9 search folds, 3 seeds per arm, decided on validation IC paired by fold:

- Ran: edge modes (magnitude, signed, shuffled, constant) at raw and percent `beta_scale`,
  a feature ladder (price → + macro state → + exposures → + interactions), a 24-setting
  sweep (ridge 10/100/1000, window 126/252, hidden 16/32, lr 0.003/0.01) plus ridge
  3000/5000, and final runs with backtests.
- Raw betas were invisible to the model; `percent` made `edges` and `interaction_*` matter
  and raised GATv2 validation IC by +0.019 (CI +0.001 to +0.037). `percent` is frozen.
- Real edges do not beat shuffled (−0.008, CI −0.037 to +0.021), and GATv2 does not beat
  the matched MLP in any arm: macro → ETF edges deliver nothing the MLP's node columns
  lack. Macro state helps both models.
- The sweep has no robust winner (best setting best in 1 of 9 folds), tuned test IC
  (GATv2 0.010, MLP 0.014) is below untuned (0.027), and the top-3 backtest at 3 bps
  matches SPY at best (MLP 2.72, SPY 2.70, GATv2 2.47 growth of $1, 2015-2023).
- `lag_bars` robustness was skipped: there is no positive result to stress-test. Tests (`tests/graphs/test_macro.py`) use synthetic dates, small fold/window
settings and generated prices/macros. They check timing, missingness, layout, labels,
matched feature access, edge controls, level and inversion settings, serialization,
disjoint batches, finite gradients, shared training, source provenance logging, reports
and exclusion of held-out prediction dates. `tests/data/test_macro_build.py` and
`tests/data/test_build.py` check the dataset build against a fake Massive client (joins,
dividend adjustment, refused joins, look-ahead, all-or-nothing writes). No performance
inference can be drawn from fixture metrics.

Earlier standalone pilot: [write-ups](../research/macro-sensitivity-pilot/), code at tag
`macro-sensitivity-pilot`.
