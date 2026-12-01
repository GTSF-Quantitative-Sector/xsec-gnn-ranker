# glasso_corr

Config: [`config/graphs/glasso_corr.yaml`](../../config/graphs/glasso_corr.yaml).
Builder: `residual_glasso` ([`src/gnns/graphs/glasso.py`](../../src/gnns/graphs/glasso.py)).

## Hypothesis

Co-movement between names beyond what the market explains carries cross-sectional signal:
a name's neighbors in the partial-correlation graph help rank it. Graph lift (the model's
test IC minus its matched MLP's) measures it. This is Phase 1 of the correlation track;
each name's strongest neighbors later become the candidate leader pool for the Phase 2
lead-lag network, which has to beat this construction's held-out rank IC.

## Nodes, edges, features

- **Nodes:** the 11 GICS sector ETFs (`config/universes/sector_etfs.txt`), one node type
  `equity`. Every node is a target. A node enters once it has `features.min_history_bars`
  of history, so XLRE and XLC join later than the rest.
- **Edges:** at each `t`, daily close-to-close returns over the last `window_bars` returns,
  optionally regressed on a market series first (`market`). Graphical lasso on their
  correlation matrix gives a sparse precision matrix P, and every pair with a nonzero
  partial correlation `pcorr_ij = -P_ij / sqrt(P_ii * P_jj)` gets one undirected edge, stored
  in both directions, type `partial_corr`. `edge_weight = |pcorr|`. Edge columns: `pcorr`
  (signed) and `corr` (the plain correlation graphical lasso started from). Neither reaches
  the model unless listed in `model_edge_attrs`.
- **Node features:** the graph file's `features.list` (momentum 20 and 60, volatility 20).
  The builder adds no columns and marks none prescaled. The project plan's fundamentals and
  regime state are not in the FeatureEngine yet.

## Datasets needed

- `sector_etfs` prices (`gnns build-data`).
- `benchmarks` prices for the backtest (SPY, BIL).
- No extra `sources:`.

## Params

The graph file is laid out in sections: §1 construction (fixed), §2 shared data side
(`params`, `features`, `extra_model_features`), §3 GNN (`model`, `model_edge_attrs`), §4
baseline, §5 `sweep:`. What `gnns sweep` does with each: `docs/RESEARCH_PROTOCOL.md`,
"Settings: tuned vs fixed". The Sweep column says whether a param is a tuning choice.

| Param | Meaning | Sweep |
| :-- | :-- | :-- |
| `window_bars` | returns per estimate. Must be `<= features.min_history_bars`, which `build_snapshots` checks (`gnns sweep` raises `min_history_bars` to cover it). | tunable |
| `alpha` | graphical lasso penalty on the correlation matrix. Larger is usually sparser, but on highly correlated data the edge count is not monotone in it. | tunable |
| `market` | series regressed out of each window's returns before graphical lasso (default `none`). `none`: partial correlation already conditions each pair on every other node, which together span the market. `universe_mean`: each node's leave-one-out mean of the others, with intercept and beta by OLS over the window; on small universes it hides edges between names that share a factor. | tunable |
| `neighbor_momentum` | bar counts k (default none); each adds a node column `nbr_mom_<k>`, the node's neighbors' return over the last k bars weighted by pcorr / sum of \|pcorr\| (a negatively linked neighbor's rise counts as a fall; a node without neighbors gets the column's median). Each k must be `<= window_bars`. The columns reach the models only when listed in `extra_model_features`, so the plain `mlp` baseline can use the graph through them. | fixed: changes the column set that `extra_model_features` lists |
| `signed_edges` | `false` (default): one edge type, `partial_corr`. `true`: two, `positive` and `negative` by the sign of the partial correlation, so the relation-aware `rgatv2` (`relations: 2`) learns separate attention and weights for each, as THGNN does with positive and negative correlation. Edges, weights and columns are otherwise the same. | tunable, together with `model.name: rgatv2` (a separate sweep, since the architecture is fixed per sweep) |
| `persist_windows`, `persist_min`, `persist_step` | persistent edges (default 1, 1, 5: off). With `persist_windows` > 1, an edge is kept only if it is also nonzero in at least `persist_min` of the last `persist_windows` windows, which end `persist_step` bars apart (the current one included; its value is today's). The price window grows by `(persist_windows - 1) * persist_step` bars, so `features.min_history_bars` must cover that too (`gnns sweep` raises it). Each earlier window is estimated on that date's own node set, as that date's snapshot was, so when `persist_step` is a multiple of `horizon_bars` its solve comes from the cache, even after nodes join or leave. A pair is judged only on the windows where both were nodes: a stock that just joined keeps today's edges instead of losing all of them for the whole persistence span (new index members tend to be recent winners, so that would tie missing graph columns to momentum). | tunable |
| `centrality` | kinds among `degree` (share of the other nodes in the estimate it links to), `strength` (sum of its \|pcorr\|) and `eigenvector` (leading eigenvector of \|pcorr\|, scaled to a maximum of 1) (default none); each adds a node column `cent_<kind>` from the snapshot's edges (after persistence). They reach the models only when listed in `extra_model_features`. | fixed: changes the column set |
| `random_edges` | `true`: the control run (default `false`). Each date's edges are rewired at random by double edge swaps (Maslov and Sneppen 2002), keeping every node's degree and the set of edge values and columns, and network momentum and centrality follow the rewired graph. A GNN that does as well here gains nothing from which names are linked: a September 2026 study of S&P 500 stocks (BSIC, "Trading the Network I") found a GAT on a random graph scored higher rank IC than on the 60-day correlation graph at some densities. The draw is seeded by the date, so it is the same in every run. | fixed: a separate run per setting, never selected by a sweep |
| `peer_deviation` | bar counts k (default none); each adds a node column `peer_dev_<k>`, the node's own return over the last k bars minus its neighbors' (weighted as `nbr_mom_<k>`; a node without neighbors gets the column's median). Each k must be `<= window_bars`. A stock's return relative to its most correlated peers tends to reverse (Chen, Chen, Chen and Li 2019; within industries, Da, Liu and Schaumburg 2014), and a GATv2 layer, a weighted average of a node and its neighbors with non-negative weights, cannot form that difference itself. The columns reach the models only when listed in `extra_model_features`. | fixed: changes the column set |
| `min_coverage` | share of the window's returns a node needs to join the estimate (default 0.9). Its other gaps are filled with the mean after standardizing. A node below it stays in the snapshot with no edges and is scored on its own features. | fixed (a data-quality floor) |

The estimate always uses the requested `alpha`. With fewer nodes than returns, sklearn's
coordinate descent solves it; with as many nodes as returns or more (an S&P 500 window),
or wherever coordinate descent fails, an ADMM solver of the same problem does
(`stats.glasso_precision`). A solve that does not converge logs a warning with the date.
Solves are cached in `.cache/glasso/` (exact: keyed by their input), so later builds,
sweep combinations with the same estimate settings and `lead_lag` reuse them.

## Limitations

- 11 nodes. Cross-sectional IC on 11 names is noisy, and the held-out period is sized for
  a mean IC of about 0.05 (`docs/RESEARCH_PROTOCOL.md`). This construction is meant for
  the point-in-time stock universe (#1); on ETFs it shows the builder works.
- `alpha` binds weakly on these ETFs: each node keeps about 5 to 6 of its 10 possible
  neighbors at alpha 0.1, 0.3 and 0.5.
- The project plan residualizes on the market first. The default skips it, because on
  planted data partial correlation alone did as well at 50 names and better than a
  leave-one-out mean on small universes (`src/gnns/graphs/CLAUDE.md`). That test has one
  market factor with equal betas; a stock-like synthetic recheck with unequal betas and 11
  sector factors agreed (`src/gnns/graphs/CLAUDE.md`), and the stock sweep decides. A true market series (SPY through
  `load_sources`) is not implemented.
- 818 snapshots on 11 nodes take about 12 seconds. At S&P 500 size one solve took 9 to 75
  seconds on synthetic returns (shared machine, idle priority), so the first build of each
  estimate setting takes hours there; the cache makes later ones fast. Timings:
  `src/gnns/graphs/CLAUDE.md`.

## Status

Phase 1 builder, run on sector ETFs and, locally, on 96 large US stocks (last section).
Tuning (`window_bars`, `alpha`, `market`) and the held-out score wait for the
point-in-time stock universe (#1).

Some ETF runs below used code that was not committed yet (their MLflow `git_sha` ends in
`-dirty`: the 2026-11-10, network momentum and signed-edge runs). Rerun on the final code
with seeds 0 to 4, the default gives `gatv2` -0.005 and `mlp` -0.007 test IC, against
-0.004 and -0.007 in the first table.

Sector-ETF runs, 2026-11-10: search folds only, 3 seeds each, default config unless named.
Means over seeds; lift is the model's test IC minus its matched MLP's on the same run, with
its standard deviation across seeds.

| Setting | Model val IC | Test IC, model | Test IC, MLP | Test IC lift |
| :-- | --: | --: | --: | --: |
| `glasso_corr`, `gatv2` | 0.114 | -0.004 | -0.007 | +0.003 (sd 0.009) |
| `glasso_corr`, `graphsage` | 0.106 | -0.005 | -0.007 | +0.002 (sd 0.012) |
| `glasso_corr`, `market: universe_mean` | 0.122 | +0.002 | -0.007 | +0.009 (sd 0.012) |
| `sector_etf_corr` (fully connected) | 0.112 | -0.010 | -0.010 | +0.000 (sd 0.010) |

No signal and no graph lift beyond seed noise: every run's test IC has |t| < 1.4, and the
MLP alone is no better. `universe_mean` has the highest validation IC, but by less than the
spread across seeds, and it lost on planted data, so the default stays `none` until the
stock universe can decide. As expected on 11 names; the builder works end to end.

Network momentum, sector ETFs, 2026-11-29: the default config with and without
`neighbor_momentum: [5, 20, 60]` (columns listed in `extra_model_features`), same folds,
seeds 0 to 2, code at the commit that added it. Change = with minus without, paired by seed.

| Model | Test IC without | Test IC with | Change (sd over seeds) |
| :-- | --: | --: | --: |
| `mlp` | -0.007 | -0.006 | +0.001 (sd 0.007) |
| `gatv2` | -0.011 | -0.000 | +0.011 (sd 0.013) |

No test-period signal from the neighbors' momentum on 11 ETFs: the MLP doesn't move, and
GATv2's change is within seed noise (positive in 2 of 3 seeds). The models do lean on the
columns on validation dates (scrambling `nbr_mom_20` costs 0.04 of the MLP's and 0.07 of
GATv2's validation IC), which did not carry over to the test years. GATv2's default test IC
here (-0.011) differs from the table above (-0.004, on older `main`) by less than its seed
spread. The S&P 500, with about 25 neighbors per name, is the real test.

Signed edges, sector ETFs, 2026-11-29: same folds and seeds 0 to 2, against the default
`gatv2` runs above. The `mlp` baseline is identical in all three (test IC -0.007).

| Setting | Val IC | Test IC | Minus default `gatv2`, test IC |
| :-- | --: | --: | --: |
| `gatv2` (default) | 0.116 | -0.011 | |
| `gatv2`, `model_edge_attrs: [pcorr]` (sees the sign) | 0.093 | -0.010 | +0.001 (sd 0.010) |
| `rgatv2`, `signed_edges: true` | 0.096 | +0.012 | +0.023 (sd 0.022) |

Nothing significant: `rgatv2`'s test IC has t 0.7, it is ahead in 2 of 3 seeds, and its
validation IC is below the default's, so a sweep, which selects on validation, would not
pick it. With `market: none` only about 5% of ETF edges are negative, so the split mostly
adds the node's own transform. Worth a sweep on the S&P 500, where both signs are common.

Persistent edges, sector ETFs, 2026-11-30. Edges are already fairly stable here: 94% of a
snapshot's edges were in the one before, 89% in all of the last three, and an edge's run
lasts a median of 4 snapshots. So the test asks for more: an edge must be in 3 windows 20
bars apart (`persist_windows: 3`, `persist_min: 3`, `persist_step: 20`), which keeps 77% of
edges (30 to 23 per snapshot). Both settings use `features.min_history_bars: 100`, so the
folds match; seeds 0 to 2.

| Setting | Val IC, `gatv2` | Test IC, `gatv2` | Test IC, `mlp` |
| :-- | --: | --: | --: |
| default | 0.111 | -0.016 | -0.009 |
| persistent edges | 0.120 | +0.003 | -0.009 |

The first variant where validation and test agree: `gatv2` gains +0.019 (sd 0.011) test IC,
positive in all 3 seeds, and 0.009 validation IC. It still has no signal (t 0.1): on these
ETFs persistence stops the graph from hurting rather than making it help. The seeds share
the same data, so the consistency across them is not significance. Include it in the S&P
500 grid.

Centrality, sector ETFs, 2026-11-30: the default config with `centrality` columns listed in
`extra_model_features`, against the default runs above (same folds, seeds 0 to 2).

| Columns | Test IC, `mlp` | Test IC, `gatv2` |
| :-- | --: | --: |
| none (default) | -0.007 | -0.011 |
| `degree`, `strength`, `eigenvector` | +0.022 (t 1.1 to 1.7) | +0.030 (t 1.1 to 2.7) |
| `degree` only | -0.008 | +0.001 |

The lift with all three is real in the data but is not network signal: it is a sector
label. Eigenvector centrality is 62% fixed per ETF (strength 50%, degree 26%): cyclical
sectors sit at the center (XLI 0.98, XLY, XLB, XLF, XLK above 0.8) and defensives and energy
at the edge (XLU 0.49, XLE, XLRE, XLP, XLV), and cyclicals mostly beat defensives over the
test years. Degree, which mostly moves over time, gives nothing (`mlp` -0.001, `gatv2`
+0.012 with t near 0). On the S&P 500, test centrality against a sector control, or it will
look like signal for the same reason.

A follow-up on the same 504 test dates (column rank ICs, no training) shows how much of it
is a fixed ordering of the ETFs. Each ETF's running mean of eigenvector centrality (every
snapshot up to `t`, so known at `t`) has the column's full rank IC, +0.038 (t 2.1), and the
day's deviation from that mean has +0.014 (t 0.8). Even degree's running mean shows +0.038
(t 2.2), while degree itself gives +0.002. Market beta is only part of that ordering:
eigenvector centrality correlates +0.51 across ETFs with 60-bar beta to SPY, and removing
beta leaves +0.025 (t 1.8), two thirds of its IC. XLE has a beta of 1.05 but sits at the
edge of the graph, next to XLU (beta 0.50). So beta alone is not enough of a control; the
S&P 500 test needs a sector control (a sector-neutral IC) as well.

### Stock check (local, preliminary), 2026-12-01

96 large US stocks, 7 to 9 per GICS sector, daily bars 2010 to mid-2026 from Yahoo's public
chart endpoint (dividend-adjusted like Massive's; `scripts/stock_check/` rebuilds the data
and reruns everything, `docs/experiments/stock_check.md` has the details). They are today's
large caps, so the list has survivorship bias: an early read, not the project's result.
Settings were fixed before any stock data was seen (the S&P 500 draft's window 120,
alpha 0.35, `market: none`); `eval.quantiles` 10 and `backtest.top_k` 10. Search folds
only: 454 weekly test dates, 2014 to 2023.

The graph finds economic structure from prices alone: about 15 neighbors per stock, 31%
of edges joining two stocks of the same sector against 8% for random pairs (29 to 43%
across alpha 0.2 to 0.5 and window 60), and 89% of a week's edges still there the next
week. `random_edges` keeps every degree and brings the same-sector share to 8.6%.

Peer-relative reversal, no training (681 weekly dates, 2010 to 2023): the rank IC of a
stock's own 1-day return is -0.008 (t -0.96); its 1-day return minus its glasso
neighbors' (`peer_dev_1`) has -0.016 (t -3.65), significant in both halves (t -2.85 and
-2.30). Sector peers give -0.014 (t -3.06), random neighbors with the same degrees -0.008
(t -1.08). The 5-day version: -0.012 (t -2.66). So glasso picks peers about as good as
GICS sectors without being told them, and better than random ones (by 0.0075, t -1.3,
not significant on its own). Plain momentum, volatility and `nbr_mom_<k>` showed nothing
(|t| < 1).

Models, seeds 0 to 4, default inputs:

| Run | Test IC | Minus `mlp`, paired by seed |
| :-- | --: | --: |
| `gatv2` | -0.001 | +0.008 (t 1.0, ahead in 4 of 5 seeds) |
| `mlp` | -0.009 | |
| `gatv2`, `random_edges` | -0.007 | +0.002 |

`gatv2` beats the random graph by +0.006 (t 0.65, 4 of 5 seeds): consistent, not
significant. Its lead is between sectors: the sector-neutral IC lift is -0.003. No model
has signal of its own (every |t| < 1); the default inputs have no 1-day return, and GATv2
cannot form the peer difference above, which is why `peer_deviation` exists.

Ideas on the same names and folds, seeds 0 and 1 (the two losses are in
`src/gnns/train/losses.py`; full write-up, commands and settings:
`docs/experiments/stock_check.md`):

| Inputs and loss | `gatv2` | `mlp` |
| :-- | --: | --: |
| default, ListMLE (seeds 0 to 4) | -0.001 | -0.009 |
| + `momentum` 1 and 5 | +0.008 | -0.014 |
| + those and `peer_deviation: [1, 5]` | +0.008 | -0.010 |
| same, with `random_edges` | -0.005 | -0.011 |
| + peer columns, IC loss (minus the correlation with ranked returns) | +0.013 | +0.012 |
| + peer columns, top-10 ListMLE (only the 10 best returns' order counts) | +0.014 | +0.015 |

- With the peer columns, `gatv2` on the glasso graph beats `gatv2` on the random graph by
  +0.013 (t 1.2) and its own `mlp` by +0.018 (t 2.1), in both seeds.
- The loss mattered most. Top-10 ListMLE moved the `mlp` from -0.010 to +0.015 test IC
  and its top 10's return over the equal-weighted 96 by +11%/yr gross (t 1.3), in both
  seeds; with it, `gatv2` and `mlp` tie.
- No configuration is significant on its own (best t about 1.2 over 454 dates). The
  trained models' weekly IC varies 2.5 times as much as the raw peer signal's (standard
  deviation 0.28 against 0.11), which suggests bets on market-wide styles (volatility,
  momentum) that swing week to week; training on beta- or sector-neutral returns is the
  next thing to try.
- About a dozen comparisons on 2 seeds: these are directions for the S&P 500 sweep
  (`peer_deviation: [1, 5]` with `momentum` 1 and 5 in the features, and a top-k loss),
  not findings.
