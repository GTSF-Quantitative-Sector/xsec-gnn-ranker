# lead_lag

Config: [`config/graphs/lead_lag.yaml`](../../config/graphs/lead_lag.yaml).
Builder: `lead_lag` ([`src/gnns/graphs/leadlag.py`](../../src/gnns/graphs/leadlag.py)).
Model: `leadlag`, baseline `lstm` ([`src/gnns/train/models.py`](../../src/gnns/train/models.py)).

## Hypothesis

One name's moves anticipate another's by a few bars, and that directional, lagged flow
carries signal beyond the contemporaneous co-movement of `glasso_corr`. This is Phase 2 of
the correlation track: instead of a fixed graph, the model picks each name's leaders and
their lags at every snapshot, trained on the ranking objective. Lead-lag lift is
`leadlag`'s test IC minus `lstm`'s (same encoder, head and inputs, no leaders). To justify
its complexity it also has to beat `glasso_corr`'s held-out rank IC.

## Nodes, edges, features

- **Nodes:** the 11 GICS sector ETFs (`config/universes/sector_etfs.txt`), one node type
  `equity`. Every node is a target. A node enters once it has `features.min_history_bars`
  of history.
- **Edges:** candidates, not answers. At each `t`, the same graphical lasso estimate as
  `glasso_corr` (same window and settings); each node's `top_n` largest nonzero |partial
  correlations| become directed edges leader to follower (`edge_index[0]` is the
  candidate leader), type `candidate_leader`. `edge_weight = |pcorr|`; edge columns `pcorr`
  and `corr`. A node with fewer nonzero partial correlations keeps fewer candidates (16%
  of node-dates on the ETFs have fewer than 5); a node below `min_coverage` has none.
- **Node features:** the graph file's `features.list` (momentum 20 and 60, volatility 20,
  as in `glasso_corr`), then each channel's last `seq_bars` bars, named `<channel>_<k>`
  with `k = 0` the bar ending at `t`:
  - `ret`: close to close.
  - `open`, `high`, `low`: relative to the same bar's close.
  - `volume`: log volume minus its mean over the node's window, so ranking it across
    nodes does not rank size.

  They are not prescaled: the Dataset ranks each column across nodes, so bar by bar. A
  missing value gets that bar's median across nodes. Turnover, in the project plan, needs
  shares outstanding, which the data lacks.
- **Model `leadlag`:** an LSTM reads each node's bars. Lag d (1 to `lags`) means the
  follower trails the leader by d bars. Each (candidate, lag) pair is scored by how much
  the follower's state now looks like the candidate's state d bars before `t` (cosine
  similarity in a learned projection, times a learned sharpness), plus a learned per-lag
  bias and a learned term on |pcorr|. Weights are a softmax over all of a follower's
  pairs; the top `top_k` are kept. A kept pair passes on what the leader did since the
  matched bar (its bars `k = 0 .. d-1`, summed), the move the follower has not made yet.
  `LeadLagRanker.leaders(data)` returns the kept pairs with their lags and weights.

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
| `window_bars`, `alpha`, `market` | the graphical lasso estimate, as in [`glasso_corr`](glasso_corr.md). `window_bars` must be `<= features.min_history_bars`. | tunable |
| `min_coverage` | as in `glasso_corr`. | fixed (a data-quality floor) |
| `top_n` | candidate leaders per node: its strongest partial correlations. | tunable |
| `seq_bars` | bars per node the model reads. Must be `<= features.min_history_bars` and more than the model's `lags`. | fixed: repeated in the model specs and `extra_model_features`, so a grid can't change them together |
| `channels` | which of `ret`, `open`, `high`, `low`, `volume` to pass, in that order or any other. | fixed, as `seq_bars` |
| `random_candidates` | `true`: the control run (default `false`). Each follower gets as many candidates as it had, drawn at random from the other nodes, each with the edge columns of the one it replaces. `leadlag` on Phase 1's candidates has to beat `leadlag` on these. Seeded by the date. | fixed: a separate run, never selected by a sweep |
| `lead_lag_signal` | lags to scan for the statistical baseline (default 0, off). For each candidate pair, the lag d (1 to this) where the follower's return correlates most with the leader's return d bars earlier; the follower's `ll_signal` is its leaders' moves since then, weighted by those correlations (`stats.lead_lag_signal`, after Bennett, Cucuringu and Reinert 2022), and `ll_lag` the typical lag. List them before the sequence columns in `extra_model_features`. `lstm` with `ll_signal` is the rule the learned `leadlag` has to beat. | fixed: changes the column set |

Model arguments (`model:` in the graph file): `lags` (longest lead in bars, `< seq_bars`),
`top_k` (pairs kept per follower), `hidden`, `dropout`, all tunable, and `seq_bars` and
`channels` (the channel count), which must match `params`. `extra_model_features` must
list the sequence columns in order. `gnns build-graphs` and `gnns sweep` check all three
before loading any data and print the expected list if they differ.

## Limitations

- 11 nodes: 5 candidates out of 10 others is barely a restriction. On ETFs this run checks
  the code; the stock universe (#1) is the test.
- Snapshots are `horizon_bars` (5) apart and the label runs from the next open, so leaders
  are re-picked at every snapshot rather than every day, and a one-bar lead that shows up
  in the follower's overnight gap is already priced at entry. A lead longer than the
  label has its catch-up only partly inside it.
- The graph file repeats `seq_bars` and the channel count, and lists every sequence column.
  A pattern in `extra_model_features` (a shared Dataset change) would remove the list.
- Snapshot building is dominated by graphical lasso: 818 snapshots on 11 nodes take about
  11 seconds, as for `glasso_corr`. With the same estimate settings as `glasso_corr`, the
  build reuses its cached solves (`.cache/glasso/`), which matters at S&P 500 size.

## Status

Phase 2 model and builder, run on sector ETFs and, locally, on 96 large US stocks (last
paragraph). Tuning and the held-out comparison with `glasso_corr` wait for the
point-in-time stock universe (#1).

The 2026-11-10 ETF runs used code before a rebase, with uncommitted changes, so their
commit is not in this history. Five of the six statistical-baseline runs below are on the
commit "Document the lead_lag_signal param" (one on the commit before it, with
uncommitted changes), and their default `lstm` reproduces that table's exactly. (Local
MLflow records these runs under commit IDs from before this branch's commits were
rewritten to a noreply author email; the code is the same.)

Planted test (`tests/train/test_planted_lead_lag.py`): 6 followers repeat a leader's bars
2 bars later among 12 nodes, with 3 candidates each in random order and fresh series every
snapshot. The best possible test IC is 0.51. `leadlag` reaches 0.33 (t 10.5) and puts its
largest weight on the true leader at the true lag for 85% of followers; `lstm` gets -0.05.
With a weight of 1 on the true leader's edge and 0 elsewhere, `leadlag` reaches 0.42 and
finds the pair every time, which checks the |pcorr| prior's path.

Sector-ETF runs, 2026-11-10: search folds only, 3 seeds each, default config unless named.
Means over seeds; lift is `leadlag`'s test IC minus `lstm`'s on the same run, with its
standard deviation across seeds.

| Setting | Val IC, `leadlag` | Test IC, `leadlag` | Test IC, `lstm` | Lead-lag lift |
| :-- | --: | --: | --: | --: |
| `lead_lag` (lags 1 to 5) | 0.126 | -0.002 | +0.015 | -0.017 (sd 0.013) |
| `lead_lag`, `lags: 1` | 0.120 | -0.012 | +0.015 | -0.028 (sd 0.010) |

No lead-lag signal on the ETFs. No run's test IC reaches |t| 1.7, and the lift is negative
in all 6 runs: on 11 names with 5 candidates each, the leader message adds noise. `lstm`
alone is within noise of zero and of `glasso_corr`'s MLP (-0.007). As for Phase 1, the
stock universe is the real test.

Statistical baseline, sector ETFs, 2026-11-30: the default config with and without
`lead_lag_signal: 5` (`ll_signal` listed first in `extra_model_features`), same folds,
seeds 0 to 2. The default `lstm` reproduces the run above exactly (+0.0153).

| Setting | Test IC, `leadlag` | Test IC, `lstm` |
| :-- | --: | --: |
| without the signal | -0.006 | +0.015 |
| with `ll_signal` | +0.007 | +0.007 |
| `ll_signal` alone as the score (no training) | | +0.002 (t 0.1) |

No lead-lag signal on the ETFs, learned or statistical. With the signal, `lstm` changes
by -0.009 (sd 0.013) and barely uses it (permutation importance 0.002); the learned
`leadlag` without it trails `lstm` with it by 0.013 (sd 0.020). The chosen lags average
2.95 and spread over 1 to 5 (6% near 1, 47% above 3), which is what picking the largest of
five noisy correlations gives when there is no lead. Rerun both on the S&P 500, where the
literature finds large, liquid names leading.

Stock check (local, preliminary), 2026-12-01: the 96 large caps of `glasso_corr`'s stock
check (survivorship-biased Yahoo data; `docs/experiments/stock_check.md`), the S&P 500
draft's settings (window 120, alpha 0.35, `top_n` 10, lags 5, `top_k` 3), search folds
only, 454 weekly test dates, seed 0 only (a run takes about 16 minutes here). `leadlag`
-0.013, `lstm`
-0.012, `leadlag` on random candidates -0.015 test IC: no lead-lag lift, and `leadlag`
trails `glasso_corr`'s `gatv2` (-0.001) on these names. More seeds and the S&P 500 are
still to run.
