# Stock check: both phases on 96 large US stocks (preliminary)

2026-12-01. An early read on stocks before the point-in-time S&P 500 universe (#1, #25)
exists. Code and settings: `scripts/stock_check/`. Summaries in
`docs/graphs/glasso_corr.md` and `docs/graphs/lead_lag.md` ("Stock check").

## Setup

- **Names:** 96 large US stocks in `scripts/stock_check/tickers.csv`, 7 to 9 per GICS
  sector, each listed under the same ticker since before 2010 and chosen to avoid large
  spin-offs (which dividend adjustment does not cover). AVB, EQR and EA were on the list,
  but Yahoo had no data for them.
- **Data:** daily bars 2010-01-04 to 2026-06-30 from Yahoo Finance's public chart endpoint
  (free, no key), not Massive. OHLC are multiplied by adjclose / close, the backward
  dividend factor `store.adjust` applies to Massive's bars. Every stock has all 4,147
  bars; the 22 one-day moves over 25% are real events (March 2020 in energy, Netflix
  earnings).
- **Survivorship bias:** these are today's large caps, so the list knows which names
  survived and grew. That inflates absolute returns and any backtest. Graph and no-graph
  models see the same names, so lifts are less affected, but this is not the project's
  result.
- **Settings**, fixed before any stock data was seen: the S&P 500 drafts' window 120,
  alpha 0.35, `market: none`, `top_n` 10, lags 5, `top_k` 3. `eval.quantiles` 10 and
  `backtest.top_k` 10 in place of the ETF-sized 11 and 3.
- **Search folds only:** 454 weekly test dates, 2014 to 2023. The held-out period (2024 on)
  was never scored.

## How to rerun it

Each step is one command from the repo root, in the `gnns` env:

    python scripts/stock_check/fetch_yahoo.py           # data/largecap99/1d, ~2 minutes
    python scripts/stock_check/graph_diag.py            # the graph's structure
    python scripts/stock_check/graph_diag.py params.random_edges=true
    python scripts/stock_check/factor_study.py          # peer reversal, no training
    python scripts/stock_check/train.py glasso_largecap99 0 --label s_glasso --runs-log runs.log cfg.eval.quantiles=10 cfg.backtest.top_k=10
    python scripts/stock_check/analyze.py runs.log s_glasso:model-s_glasso:baseline

`train.py` takes the graph file (`glasso_largecap99` or `lead_lag_largecap99`), the seed,
and overrides as in a sweep grid; `cfg.` prefixes a `config/config.yaml` path. The runs
below used, besides `cfg.eval.quantiles=10 cfg.backtest.top_k=10`:

| Label | Graph file | Overrides |
| :-- | :-- | :-- |
| `s_glasso` | glasso | none |
| `s_glasso_random` | glasso | `params.random_edges=true` |
| `s_leadlag` | lead_lag | none |
| `s_leadlag_random` | lead_lag | `params.random_candidates=true` |
| `i_short` | glasso | `features.list=[...]` adding `{name: momentum, bars: 1}` and `{name: momentum, bars: 5}` to the three defaults |
| `i_peer` | glasso | `i_short`'s, `params.peer_deviation=[1, 5]`, `extra_model_features=[peer_dev_1, peer_dev_5]` |
| `i_peer_random` | glasso | `i_peer`'s, `params.random_edges=true` |
| `i_peer_ic` | glasso | `i_peer`'s, `cfg.train.loss=ic` |
| `i_peer_top10` | glasso | `i_peer`'s, `cfg.train.loss=listmle_top10` |
| `i_peer_res` | glasso | `i_peer`'s, `model.name=rgatv2 model.relations=1` |

A glasso run takes about 4 minutes and a lead-lag run about 16 on a shared machine (2
threads); all solves are cached after the first build.

## The graph on real stocks

Search years, 681 snapshots (2010 to 2023). "Same sector" is the share of edges joining two
stocks of the same sector; random pairs would give 8.2%.

| Window, alpha | Neighbors per stock, mean (10th to 90th percentile) | Same sector |
| :-- | :-- | --: |
| 120, 0.35 (the draft) | 15.2 (10.3 to 21.0) | 31.1% |
| 120, 0.2 | 16.3 (14.3 to 18.2) | 28.6% |
| 120, 0.5 | 10.4 (4.2 to 21.2) | 42.6% |
| 60, 0.35 | 13.9 (9.3 to 17.7) | 29.8% |
| 120, 0.35, `random_edges` | 15.2 (10.3 to 21.0) | 8.6% |

- Graphical lasso finds sector structure from prices alone, about 4 times the chance rate,
  and more so the sparser the graph: the strongest links are within sectors.
- Edges are stable: 89% of a snapshot's edges are in the next one, 77% four later. 99.8%
  are positive partial correlations.
- Density follows the market's correlation level, most at alpha 0.5: about 3 neighbors
  per stock in 2017, 17 to 20 in 2010 and 2020. At alpha 0.2 it stays between 13 and 20
  every year.
- The random-graph control keeps every degree and edge value and removes the sector
  structure, as intended.

## Peer-relative reversal (no training)

Rank IC with the training label (open of t+1 to open of t+6) over the 681 weekly search
dates. `dev_k` is a stock's k-day return minus its peers': glasso neighbors (weighted as
`nbr_mom_k`, the `peer_deviation` option), random neighbors with the same degrees, or the
other stocks in its sector. Negative IC means reversal.

| Factor | k = 1 | k = 5 | k = 20 |
| :-- | --: | --: | --: |
| Own return (`momentum_k`) | -0.0078 (t -0.96) | -0.0052 (t -0.62) | -0.0036 (t -0.42) |
| Glasso neighbors' return (`nbr_mom_k`) | +0.0039 (t 0.39) | +0.0044 (t 0.44) | -0.0027 (t -0.27) |
| Own minus glasso neighbors | **-0.0158 (t -3.65)** | **-0.0121 (t -2.66)** | -0.0054 (t -1.14) |
| Own minus sector peers | -0.0136 (t -3.06) | -0.0138 (t -2.77) | -0.0068 (t -1.36) |
| Own minus random neighbors | -0.0083 (t -1.08) | -0.0041 (t -0.53) | -0.0040 (t -0.49) |

- Plain momentum, `volatility_20` (+0.0106, t 0.97) and network momentum show nothing
  significant at a weekly horizon on these names. The peer-relative return does, in both
  halves (1-day, glasso: 2010 to 2016 t -2.85, 2017 to 2023 t -2.30).
- The literature predicts it: a stock's return relative to its most correlated peers
  reverses (Chen, Chen, Chen and Li 2019, Management Science), and short-term reversal is
  stronger within industries (Da, Liu and Schaumburg 2014, Management Science).
- Glasso peers beat random ones by 0.0075 (k = 1, t -1.29) and 0.0080 (k = 5, t -1.40)
  and tie sector peers (within 0.002, |t| < 0.7): without being told any sector, the
  graph picks peers as good as GICS sectors here. On 500 names it may be finer than 11
  sectors; rerun this test there.
- 17 factors were looked at. The 1-day glasso version (p about 0.0003) survives a
  Bonferroni correction for all 17, and it came from the literature, not from the data.
- As a long-only top 10 (each week the 10 stocks furthest behind their peers yesterday,
  minus the equal-weighted 96, gross, annualized): glasso peers +5.5%/yr (t 2.09), sector
  peers +6.7%/yr (t 2.46), random peers +5.1%/yr (t 1.42), own 1-day return alone
  +4.7%/yr (t 1.25). A 1-day signal rebalanced weekly replaces most of the portfolio
  every week, so at 3 to 6 bps per side costs take roughly 3 to 6%/yr: most of it. Its
  IC is the stronger case.

## Trained models, default inputs

Paired by seed and date. Top 10 minus all is the ensemble of seeds' top 10 against the
equal-weighted 96, gross, %/yr.

| Run | Seeds | Test IC | Sector-neutral IC | Top 10 minus all |
| :-- | --: | --: | --: | --: |
| `gatv2` (glasso) | 5 | -0.0009 | -0.0084 | +1.4 |
| `mlp` | 5 | -0.0093 | -0.0059 | -4.3 |
| `gatv2`, `random_edges` | 5 | -0.0070 | -0.0048 | -2.7 |
| `leadlag` | 1 | -0.0130 | -0.0094 | -3.9 |
| `lstm` | 1 | -0.0120 | -0.0072 | +0.2 |
| `leadlag`, `random_candidates` | 1 | -0.0149 | -0.0102 | -5.1 |

- `gatv2` minus `mlp`: +0.0084 (t 1.02), ahead in 4 of 5 seeds; minus the random graph
  +0.0061 (t 0.65), 4 of 5. Consistent, not significant, and gone within sectors (the
  sector-neutral lift is -0.0027).
- No model has signal of its own (every |t| < 1.6). Phase 2 shows no lead-lag lift on its
  one seed and trails Phase 1's `gatv2`.

## Ideas (seeds 0 and 1)

| Inputs and loss | `gatv2` | `mlp` | Top 10 minus all (`gatv2`, `mlp`) |
| :-- | --: | --: | :-- |
| default, ListMLE (5 seeds) | -0.0009 | -0.0093 | +1.4, -4.3 |
| + `momentum` 1 and 5 (`i_short`) | +0.0076 | -0.0141 | -1.8, -5.1 |
| + those and `peer_deviation: [1, 5]` (`i_peer`) | +0.0080 | -0.0095 | +0.4, -3.6 |
| same, `random_edges` (`i_peer_random`) | -0.0051 | -0.0112 | -3.5, -5.7 |
| + peer columns, IC loss (`i_peer_ic`) | +0.0134 | +0.0121 | +3.8, +3.4 |
| + peer columns, top-10 ListMLE (`i_peer_top10`) | +0.0141 | +0.0147 | +7.6, +7.6 |
| + peer columns, `rgatv2` with 1 relation (seed 0 only) | -0.0030 | -0.0076 | +1.3, -3.3 |

- With the peer columns, `gatv2` on the glasso graph beats `gatv2` on the random graph by
  +0.0132 (t 1.23) and its own `mlp` by +0.0175 (t 2.06), in both seeds. The peer columns
  over short returns alone: `mlp` +0.0047 (t 0.96), `gatv2` +0.0004.
- The loss mattered most. Top-10 ListMLE (`src/gnns/train/losses.py`) moved the `mlp`
  by +0.0242 test IC (t 1.04; sector-neutral +0.0172) and its top 10 by about +11%/yr
  gross; `gatv2` by +0.0061. With it, `gatv2` and `mlp` tie.
- The trained models' weekly IC has a standard deviation of about 0.28, against 0.11 for
  the raw peer factor: the models carry market-wide style bets (volatility, momentum) that
  swing week to week. Training on beta- or sector-neutral returns is the next thing to try.
- About a dozen comparisons on 2 seeds: directions for the S&P 500 sweep (add
  `peer_deviation: [1, 5]` with `momentum` 1 and 5 to the features; try a top-k loss), not
  findings.

## Not run

Seed 2 of the ideas, the IC loss and the self path on default inputs, lead-lag seeds 1 to
4, a hyperparameter sweep on stocks, and transaction costs on the factor portfolios beyond
the estimate above.
