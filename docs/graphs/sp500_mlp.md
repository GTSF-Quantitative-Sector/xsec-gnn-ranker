# sp500_mlp

Config: [`config/graphs/sp500_mlp.yaml`](../../config/graphs/sp500_mlp.yaml).
Builder: `features_only` ([`src/gnns/graphs/features_only.py`](../../src/gnns/graphs/features_only.py)).
Decisions, pass rules and the arm list: GitHub issue #29.

## Hypothesis

A stock's own characteristics carry information about its next-week return relative to the
other S&P 500 members, and an MLP that scores each stock from them ranks well enough for a
long-only top-25 portfolio to beat SPY after costs. This is a stand-alone strategy, not a
GNN experiment: there is no graph. The baseline is a linear ranker on the same inputs, so the
model's lift over it is what the nonlinearity adds.

## Nodes, edges, features

- **Nodes:** the point-in-time S&P 500 (`sp500`), one share class per company, the most
  liquid (`one_class_per_company: {by: adv_63}`). About 498 a date. One node type, `equity`;
  every node is a target.
- **Edges:** none (`edge_index` has shape (2, 0)). Permutation importance reports no "edges"
  row.
- **Price features** (`features.list`, computed by the FeatureEngine from adjusted closes):

| Column | Meaning | Arm |
| :-- | :-- | :-- |
| `momentum_5` | 5-bar return: short-term reversal (the model learns the sign) | reference |
| `momentum_21`, `momentum_63`, `momentum_126` | 1-, 3- and 6-month return | reference |
| `momentum_252_21` | return from 252 to 21 bars ago: 12-month momentum without the last month | reference |
| `volatility_21`, `volatility_63` | standard deviation of daily returns | reference |
| `high_distance_252` | close / highest close of the last 252 bars, minus 1 | high and max |
| `max_return_21` | largest daily return of the last 21 bars | high and max |
| `bollinger_position_20` | (close − 20-bar average) / 20-bar standard deviation of the close | technical |
| `bollinger_width_20` | 20-bar standard deviation of the close / 20-bar average | technical |
| `vwap_distance_20` | close / 20-bar volume-weighted average price, minus 1 | technical |
| `macd_histogram_12_26_9` | MACD (12- minus 26-bar exponential average) minus its 9-bar average, / close | technical |
| `chaikin_flow_20` | where each bar closed in its range (−1 low, +1 high), volume-weighted over 20 bars | technical |
| `ma_ratio_20_50` | 20-bar average close / 50-bar average close, minus 1 | technical |

- **Builder columns** (`extra_model_features`; always in the snapshot, used by the models
  only when listed):

| Column | Meaning | Arm |
| :-- | :-- | :-- |
| `log_mktcap` | log of the company's market cap | size and liquidity |
| `turnover` | `adv_63` / market cap | size and liquidity |
| `amihud` | mean over 21 sessions of \|daily return\| / dollar volume: price impact | size and liquidity |
| `abn_volume` | `adv_20` / `adv_63`: recent volume against its usual level | abnormal volume |
| `beta_spy` | slope of daily returns on SPY's over 252 returns | market risk |
| `idio_vol` | residual standard deviation of a separate regression on SPY over 63 returns | market risk |

Every column differs by stock, so the shared `normalize: rank` scales them all and none is
marked prescaled. A missing value takes the median of the other stocks on that date, like
the FeatureEngine's. A regression needs at least half its window; otherwise the value counts
as missing.

## Datasets needed

- `sp500` prices, universe table and delistings (`gnns fetch-wrds`, `gnns build-universe`,
  `gnns build-data`).
- `benchmarks` prices: SPY (betas and the benchmark) and BIL.
- `sources:` names two datasets those commands already build, so nothing extra is fetched:
  `universe` (the universe table; its path must match `universe:`) and `market` (a price
  dataset and the ticker betas are measured against).

## Params

Sections and what `gnns sweep` does with them: `docs/RESEARCH_PROTOCOL.md`, "Settings: tuned
vs fixed".

| Param | Meaning | Sweep |
| :-- | :-- | :-- |
| `beta_bars` | returns per `beta_spy` | fixed in advance |
| `idio_bars` | returns per `idio_vol` | fixed in advance |
| `amihud_bars` | sessions averaged in `amihud` | fixed in advance |
| `adv_short_bars`, `adv_long_bars` | the adv windows in `abn_volume` and `turnover`; must be `adv_windows` of the universe | fixed in advance |

`min_history_bars` is 252 and the built data starts 260 bars before `data.start`, so a longer
window needs a rebuild.

Also fixed in advance, never tuned: `dropout: 0.0`, `top_k: 25`, `exit_rank: 50`,
`quantiles: 20`, the factor signs in `eval.factors`.

## Running the arms

Edit this construction's graph file in the working tree; don't commit per-arm edits. Each
feature arm is its own `gnns sweep`, so its linear baseline has the same inputs. The sweep
block ships with the frozen features: one combination, seeds 0, 1 and 2. The arms below
were run from the reference's 7 price features.

| Arm | Change from the reference |
| :-- | :-- |
| reference | none |
| high and max | add `{name: high_distance, bars: 252}` and `{name: max_return, bars: 21}` to `features.list` |
| size and liquidity | `extra_model_features: [log_mktcap, turnover, amihud]` |
| abnormal volume | `extra_model_features: [abn_volume]` |
| market risk | `extra_model_features: [beta_spy, idio_vol]` |
| technical | add the six technical entries below to `features.list` (13 inputs) |
| all except technical | the first four families together (15 inputs) |
| everything | all five families (21 inputs) |

The technical entries, with lengths fixed in advance (the indicators' usual settings where
one exists) and never tuned:

    - {name: bollinger_position, bars: 20}
    - {name: bollinger_width, bars: 20}
    - {name: vwap_distance, bars: 20}
    - {name: macd_histogram, fast: 12, slow: 26, signal: 9}
    - {name: chaikin_flow, bars: 20}
    - {name: ma_ratio, fast: 20, slow: 50}

"Everything" replaces "all except technical" only if its mean validation IC is higher by more
than one standard error of their paired fold differences: the technical columns largely
repeat the price features (issue #29).

1. `gnns sweep` for each arm. Note each parent run id.
2. `gnns compare <reference> <arm> ...` for the paired validation comparison that decides
   what to keep. It shows no test results.
3. With the features frozen, the architecture grid is one sweep:

       sweep:
         seeds: [0, 1, 2]
         model_grid:
           model.hidden: [[16, 8], [8, 4], [16, 16], [32, 16], [8], [16],
                          [16, 8, 4], [32, 16, 8], [8, 16, 8]]
           model.train.lr: [0.005, 0.01]
         baseline_grid:
           baseline.train.lr: [0.01]

   Then weight decay on the chosen shape (`model.train.weight_decay: [0.0, 0.0001, 0.001]`)
   with the baseline's grid (`baseline.train.lr: [0.005, 0.01]`,
   `baseline.train.weight_decay: [0.0, 0.0001]`). `gnns compare <sweep>` compares every
   combination with that sweep's winner.
4. `gnns evaluate <sweep>` for the test-period report of a sweep's winners: seeds averaged,
   each seed, the factor rankings, both portfolios.

## Limitations

- Prices, volume and market cap only: no sector, fundamental or macro inputs.
- `turnover` divides one share class's dollar volume by the whole company's market cap, so it
  is too low for companies with several listed classes.
- Only the week after each snapshot is predicted, on one weekly calendar (every 5th bar from
  the first bar of 2010).
- Choosing settings on validation IC averaged over folds uses dates inside other folds' test
  years. `gnns evaluate` reports the IC on the test dates no fold validated on beside the full
  one.

## Status

Features frozen (issue #29): the reference's 7 price features plus high and max, size and
liquidity, abnormal volume and market risk, 15 inputs. Chosen on validation IC by the
issue's rules; every arm's gain over the reference was within noise, and the technical
indicators did not beat the 15-input set. The models' scores mostly rank stocks by low
volatility (rank correlation with `volatility_63` about −0.85).

Next: the same 15 features trained on `target: {neutralize: [volatility_63]}`, compared
with the raw target on validation IC against the forward return (`gnns compare --on
return`). The snapshots: 805 weekly dates from 2010-01-04 to 2025-12-26, 489 to 500 stocks
each (median 498), 10 search folds testing 2014 to 2023 and 2 held-out folds (2024, 2025).
