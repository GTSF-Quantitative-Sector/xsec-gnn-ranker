# macro_sensitivity: first real-data experiments (#22)

**Verdict: a null result for the graph.** On the 9 search folds (test years 2015-2023), GATv2
on the macro-sensitivity graph does not beat the matched MLP in any arm, and real edges do
no better than shuffled ones. The one clear effect is a units fix: at raw scale the betas
were invisible to the model. The held-out period (2024 on) was never trained on or scored.

## Setup

- Construction: 11 sector ETFs, 5 context-only macro nodes (rates = inverted IEF, credit =
  HYG, vix = stitched VXX, oil = BNO, gold = GLD), 55 macro → ETF edges weighted by joint
  rolling ridge betas ([graph doc](../../graphs/macro_sensitivity.md)).
- Models: 2-layer GATv2 vs the matched MLP, which gets the same node columns (betas,
  magnitudes, interactions, macro state) but no edges. ListMLE loss on 5-bar open-to-open
  forward returns.
- Every arm: 3 seeds (0, 1, 2), stage 1 = GATv2, stage 2 = matched MLP, one final run per
  seed with test metrics, permutation importance and a top-3 long-only backtest.
- Decisions use mean validation IC only, paired by fold. Seeds share a fold's data and
  dates, so they are averaged within each fold and the 9 fold-level differences are tested
  (t with 8 df). Test IC and backtests are reported, never selected on.
- Pipeline changes in this PR: unlimited macro carry-forward logged in the manifest
  (`carried_forward`), `min_obs` removed, a vectorized lookup (build 670 s → 17 s),
  `params.beta_scale: raw | percent` and a matched constant control.

## Findings

1. **Raw betas were invisible.** Betas are ~0.001-0.01, so `edges` and `interaction_*` were
   ~100-1000x smaller than every other input; their permutation importance was ≈ 0 for both
   models. `beta_scale: percent` (×100, same information) made them matter (GATv2 `edges`
   importance +0.0002 → +0.0102, `interaction_*` +0.0005 → +0.0195) and raised GATv2
   validation IC by **+0.019** (95% CI +0.001 to +0.037, 7/9 folds). The MLP's gain was
   +0.009 (CI −0.009 to +0.027).
2. **Real edges carry no usable structure.** With percent scale, magnitude edges vs
   shuffled edges: **−0.008** (CI −0.037 to +0.021, 3/9 folds). Vs the matched constant:
   +0.010 (CI −0.013 to +0.032). Magnitude did beat signed edges (+0.018, 8/9 folds), but
   not the placebo.
3. **No graph lift anywhere.** GATv2 − MLP is negative in 12 of 13 arms (−0.005 to −0.039;
   +0.002 in the macro-state ladder rung), with a CI excluding zero in 3. This is expected
   by design: every edge points macro → ETF and everything it delivers (macro changes
   weighted by the ETF's betas) is already on the ETF's own node for the MLP.
4. **Macro state helps both models.** Feature ladder (raw scale): adding macro state to the
   price features raised GATv2 validation IC by +0.044 (CI +0.003 to +0.085) and the MLP by
   +0.020 (n.s.). Exposures and interactions added nothing significant on top.
5. **The sweep found no robust winner.** Of 26 GATv2 settings, ridge 1000 / window 252 /
   hidden 16 / lr 0.01 had the best mean (0.140) but was best in only 1 of 9 folds; no
   one-step neighbour is significantly worse (largest t ≈ 1.9). Only two patterns hold
   across matched settings: lr 0.01 beat 0.003 in 12/12 pairs (likely under-training), and
   ridge 1000 beat ridge 10 in 7/8. At ridge 1000 the joint betas shrink to 0.37x their
   size at ridge 10 and rank-correlate 0.98 with one-factor betas; ridge 3000 / 5000 keep
   that direction, shrink further, and score slightly lower (0.131), with `edges`
   importance back to ≈ 0. So the model prefers betas with less of their own detail, which
   is no support for the edges.
6. **Tuning did not carry to test.** Tuned final runs: test IC GATv2 0.010, MLP 0.014,
   below the untuned `pct-magnitude` arm (0.027 both). The signal faded after 2020: MLP
   test IC 0.056 in 2015-2019 vs −0.038 in 2020-2023 (GATv2 0.020 vs −0.003).
7. **No trading edge.** Top-3 long-only, weekly, growth of $1 at 3 bps per side
   (2015-2023): MLP 2.72 (seeds 2.69-2.77), SPY 2.70, equal-weight 11 ETFs 2.47, GATv2 2.47
   (seeds 2.26-2.70).

**Power.** Per-date IC on 11 names has SD ≈ 0.3, so the tests cannot rule out a small edge
effect (the real-vs-shuffled CI spans ±0.03). Even its upper end would not make a tradable
strategy on 11 ETFs.

## Decisions

- **Frozen:** `params.beta_scale: percent` in `config/graphs/macro_sensitivity.yaml` (user
  approved). Raw scale is a known defect, not a tuned choice.
- **Not frozen:** ridge, window, hidden and lr. The sweep winner is statistically tied with
  several settings, so the graph file keeps its defaults (ridge 10, window 252, hidden 32).
- **Robustness (`lag_bars` 1 and 5) skipped** (user decision). The check stress-tests a
  positive result for timing artifacts; with GATv2 ≈ MLP and real ≈ shuffled at lag 0,
  staler macro inputs cannot make the graph look better.
- The main sweep (parent `bcabefc0`) was interrupted after stage 1 (tagged `interrupted`).
  It was finished as `sweep-main-finish`: GATv2 fixed at the stage-1 winner and retrained on
  the same seeds, stage 2 tuning the MLP on that data, and final runs.

## Follow-ups

- **Reverse edges (ETF → macro → ETF).** Evidence: findings 2 and 3; with macro → ETF edges
  only, the graph delivers nothing the MLP lacks. This is the one change that gives the
  GNN information a node cannot see, but on 11 ETFs the expected gain is small.
- **Standardized betas (β ÷ the ETF's return SD, "option B").** Evidence: finding 1 shows
  units matter; percent fixes scale but leaves betas proportional to ETF volatility. Low
  priority given finding 2.
- **Clipping `macro_change_*`.** VXX spike days reach 8+ SD. Not tested; the post-2020 IC
  drop (finding 6) is consistent with regime sensitivity but does not isolate it.
- **One-factor (marginal) betas as an option.** Evidence: finding 5; the best ridge is the
  one that turns joint betas into near-marginal ones.
- **Seed ensembling** (#27). Seed spread is large (GATv2 validation IC sd up to 0.024,
  Sharpe 0.53-0.81 in the final runs).
- **Capped carry-forward at intraday bars** (#7).
- **Graph file `sweep:` block.** It still lists `params.ridge: [1, 10, 100]`; the run here
  used `[10, 100, 1000]` (plus 3000/5000), and ridge 1 and 10 barely differ.
- **Next construction.** Prefer stock-to-stock edges (correlation, industry, supply chain)
  on a larger universe, where a neighbour carries information a node cannot see; carry
  macro state over as context features.

## Figures

Final runs of `sweep-main-finish`; line = mean of seeds 0-2, band = range across seeds.
Made by [`make_figures.py`](make_figures.py) (usage in its docstring).

![Cumulative rank IC](figures/cumulative_ic.png)
![Top-3 equity, 3 bps](figures/equity_top3.png)
![Test IC by year](figures/ic_by_year.png)

## Tables

Arm names: `raw-*` / `pct-*` = `beta_scale` raw / percent, followed by `edge_mode`;
`raw-constant-1.0-old` = constant edges of 1.0, before the matched control;
`raw-ladder-*` = feature-ladder rungs (the full rung is `raw-magnitude`, rerun at percent
as `pct-magnitude`). All arms: window 252, ridge 10, hidden 32 for both models. The MLP is
identical across arms that differ only in edges, so its rows repeat. Validation IC is the
optimistic selection metric (best epoch); test is the search folds' test periods.
Importance is permutation importance: the drop in validation IC when the column is
scrambled within each date, mean over folds and seeds.

### A. Before / after arms and feature ladder

#### Summary (means over seeds 0-2)

| Arm | Model | Val IC (sd seeds) | Test IC | Test ICIR | Sharpe 0 / 3 / 6 bps | Return 0 / 6 bps | imp `edges` | imp `interaction_*` (sum) |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| `raw-magnitude` | GATv2 | 0.104 (0.003) | 0.026 | 0.48 | 0.50 / 0.44 / 0.38 | 9.2% / 6.8% | +0.0002 | +0.0005 |
| `raw-magnitude` | MLP | 0.135 (0.008) | 0.030 | 0.53 | 0.61 / 0.56 / 0.50 | 11.3% / 9.0% | +0.0000 | -0.0004 |
| `raw-signed` | GATv2 | 0.097 (0.008) | 0.028 | 0.51 | 0.59 / 0.54 / 0.48 | 11.0% / 8.9% | +0.0007 | +0.0008 |
| `raw-signed` | MLP | 0.135 (0.008) | 0.030 | 0.53 | 0.61 / 0.56 / 0.50 | 11.3% / 9.0% | +0.0000 | -0.0004 |
| `raw-shuffled` | GATv2 | 0.110 (0.004) | 0.026 | 0.46 | 0.49 / 0.43 / 0.38 | 8.9% / 6.8% | -0.0005 | -0.0001 |
| `raw-shuffled` | MLP | 0.135 (0.008) | 0.030 | 0.53 | 0.61 / 0.56 / 0.50 | 11.3% / 9.0% | +0.0000 | -0.0004 |
| `raw-constant-1.0-old` | GATv2 | 0.115 (0.017) | 0.032 | 0.61 | 0.56 / 0.50 / 0.44 | 10.4% / 7.8% | +0.0000 | +0.0003 |
| `raw-constant-1.0-old` | MLP | 0.135 (0.008) | 0.030 | 0.53 | 0.61 / 0.56 / 0.50 | 11.3% / 9.0% | +0.0000 | -0.0004 |
| `raw-ladder-price` | GATv2 | 0.078 (0.006) | 0.003 | 0.05 | 0.62 / 0.57 / 0.51 | 10.4% / 8.5% | +0.0000 | — |
| `raw-ladder-price` | MLP | 0.100 (0.009) | 0.009 | 0.17 | 0.42 / 0.37 / 0.31 | 7.2% / 5.2% | +0.0000 | — |
| `raw-ladder-macro-state` | GATv2 | 0.122 (0.014) | 0.015 | 0.25 | 0.57 / 0.50 / 0.42 | 10.1% / 7.2% | +0.0012 | — |
| `raw-ladder-macro-state` | MLP | 0.120 (0.009) | -0.003 | -0.05 | 0.42 / 0.35 / 0.28 | 7.5% / 4.7% | +0.0000 | — |
| `raw-ladder-exposures` | GATv2 | 0.116 (0.016) | 0.024 | 0.42 | 0.51 / 0.45 / 0.38 | 9.2% / 6.6% | -0.0000 | — |
| `raw-ladder-exposures` | MLP | 0.138 (0.005) | 0.012 | 0.21 | 0.52 / 0.46 / 0.40 | 9.5% / 7.1% | +0.0000 | — |
| `pct-magnitude` | GATv2 | 0.123 (0.011) | 0.027 | 0.48 | 0.54 / 0.47 / 0.41 | 9.9% / 7.2% | +0.0102 | +0.0195 |
| `pct-magnitude` | MLP | 0.144 (0.013) | 0.027 | 0.47 | 0.61 / 0.54 / 0.48 | 11.0% / 8.5% | +0.0000 | +0.0298 |
| `pct-signed` | GATv2 | 0.105 (0.019) | 0.024 | 0.43 | 0.52 / 0.46 / 0.40 | 9.6% / 7.2% | +0.0096 | +0.0068 |
| `pct-signed` | MLP | 0.144 (0.013) | 0.027 | 0.47 | 0.61 / 0.54 / 0.48 | 11.0% / 8.5% | +0.0000 | +0.0298 |
| `pct-shuffled` | GATv2 | 0.131 (0.014) | 0.016 | 0.29 | 0.57 / 0.50 / 0.43 | 10.7% / 7.9% | +0.0130 | +0.0182 |
| `pct-shuffled` | MLP | 0.144 (0.013) | 0.027 | 0.47 | 0.61 / 0.54 / 0.48 | 11.0% / 8.5% | +0.0000 | +0.0298 |
| `pct-constant` | GATv2 | 0.113 (0.009) | 0.013 | 0.25 | 0.46 / 0.39 / 0.33 | 8.2% / 5.8% | +0.0000 | +0.0130 |
| `pct-constant` | MLP | 0.144 (0.013) | 0.027 | 0.47 | 0.61 / 0.54 / 0.48 | 11.0% / 8.5% | +0.0000 | +0.0298 |

#### Validation IC per fold (mean over seeds)

| Arm | Model | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `raw-magnitude` | GATv2 | 0.061 | 0.180 | 0.141 | 0.085 | 0.140 | 0.153 | -0.042 | 0.109 | 0.108 |
| `raw-magnitude` | MLP | 0.209 | 0.232 | 0.134 | 0.095 | 0.174 | 0.149 | -0.016 | 0.135 | 0.105 |
| `raw-signed` | GATv2 | 0.060 | 0.166 | 0.137 | 0.102 | 0.129 | 0.151 | -0.044 | 0.109 | 0.061 |
| `raw-signed` | MLP | 0.209 | 0.232 | 0.134 | 0.095 | 0.174 | 0.149 | -0.016 | 0.135 | 0.105 |
| `raw-shuffled` | GATv2 | 0.080 | 0.182 | 0.131 | 0.099 | 0.152 | 0.150 | -0.045 | 0.096 | 0.147 |
| `raw-shuffled` | MLP | 0.209 | 0.232 | 0.134 | 0.095 | 0.174 | 0.149 | -0.016 | 0.135 | 0.105 |
| `raw-constant-1.0-old` | GATv2 | 0.130 | 0.173 | 0.158 | 0.095 | 0.136 | 0.180 | -0.039 | 0.108 | 0.090 |
| `raw-constant-1.0-old` | MLP | 0.209 | 0.232 | 0.134 | 0.095 | 0.174 | 0.149 | -0.016 | 0.135 | 0.105 |
| `raw-ladder-price` | GATv2 | 0.045 | 0.187 | -0.004 | -0.002 | 0.138 | 0.090 | 0.126 | 0.080 | 0.044 |
| `raw-ladder-price` | MLP | 0.120 | 0.196 | 0.063 | 0.027 | 0.137 | 0.112 | 0.125 | 0.059 | 0.059 |
| `raw-ladder-macro-state` | GATv2 | 0.164 | 0.190 | 0.128 | 0.018 | 0.181 | 0.155 | 0.107 | 0.114 | 0.042 |
| `raw-ladder-macro-state` | MLP | 0.176 | 0.212 | 0.141 | 0.082 | 0.119 | 0.127 | 0.047 | 0.133 | 0.040 |
| `raw-ladder-exposures` | GATv2 | 0.145 | 0.186 | 0.118 | 0.117 | 0.122 | 0.162 | -0.013 | 0.123 | 0.087 |
| `raw-ladder-exposures` | MLP | 0.213 | 0.200 | 0.148 | 0.092 | 0.163 | 0.137 | -0.004 | 0.138 | 0.153 |
| `pct-magnitude` | GATv2 | 0.115 | 0.187 | 0.120 | 0.119 | 0.182 | 0.152 | -0.016 | 0.130 | 0.119 |
| `pct-magnitude` | MLP | 0.200 | 0.190 | 0.161 | 0.108 | 0.196 | 0.162 | -0.010 | 0.149 | 0.143 |
| `pct-signed` | GATv2 | 0.064 | 0.180 | 0.136 | 0.114 | 0.160 | 0.145 | -0.027 | 0.115 | 0.060 |
| `pct-signed` | MLP | 0.200 | 0.190 | 0.161 | 0.108 | 0.196 | 0.162 | -0.010 | 0.149 | 0.143 |
| `pct-shuffled` | GATv2 | 0.198 | 0.199 | 0.141 | 0.107 | 0.163 | 0.167 | 0.005 | 0.074 | 0.124 |
| `pct-shuffled` | MLP | 0.200 | 0.190 | 0.161 | 0.108 | 0.196 | 0.162 | -0.010 | 0.149 | 0.143 |
| `pct-constant` | GATv2 | 0.110 | 0.228 | 0.144 | 0.110 | 0.168 | 0.147 | -0.043 | 0.093 | 0.063 |
| `pct-constant` | MLP | 0.200 | 0.190 | 0.161 | 0.108 | 0.196 | 0.162 | -0.010 | 0.149 | 0.143 |

#### Paired validation differences (by fold and seed)

Seeds are averaged within each fold first (they share the fold's data and dates), then the 9 fold-level differences are tested: SE = sd / 3, 95% CI with t(8) = 2.306. 'Naive SE' treats the 27 fold × seed pairs as independent, as the earlier issue comments did; it understates the uncertainty. Folds won: folds with a positive mean difference. Per fold: folds 1-9.

| Comparison | Mean | SE (fold) | 95% CI | t | Naive SE | Folds won | Per fold |
| :-- | --: | --: | :-- | --: | --: | --: | :-- |
| `raw-magnitude` GATv2 − `raw-magnitude` MLP | -0.0313 | 0.0160 | [-0.068, +0.006] | -1.95 | 0.0108 | 3/9 | -0.148 -0.052 +0.007 -0.010 -0.034 +0.004 -0.027 -0.026 +0.003 |
| `raw-signed` GATv2 − `raw-signed` MLP | -0.0383 | 0.0161 | [-0.075, -0.001] | -2.38 | 0.0116 | 3/9 | -0.148 -0.066 +0.004 +0.007 -0.045 +0.002 -0.028 -0.026 -0.044 |
| `raw-shuffled` GATv2 − `raw-shuffled` MLP | -0.0249 | 0.0158 | [-0.061, +0.012] | -1.57 | 0.0105 | 3/9 | -0.129 -0.050 -0.002 +0.005 -0.021 +0.001 -0.029 -0.039 +0.041 |
| `raw-constant-1.0-old` GATv2 − `raw-constant-1.0-old` MLP | -0.0205 | 0.0120 | [-0.048, +0.007] | -1.71 | 0.0117 | 3/9 | -0.079 -0.059 +0.025 +0.000 -0.037 +0.031 -0.024 -0.027 -0.015 |
| `raw-ladder-price` GATv2 − `raw-ladder-price` MLP | -0.0217 | 0.0106 | [-0.046, +0.003] | -2.04 | 0.0072 | 3/9 | -0.076 -0.009 -0.067 -0.030 +0.001 -0.022 +0.001 +0.021 -0.015 |
| `raw-ladder-macro-state` GATv2 − `raw-ladder-macro-state` MLP | +0.0023 | 0.0137 | [-0.029, +0.034] | +0.17 | 0.0099 | 4/9 | -0.013 -0.022 -0.013 -0.064 +0.062 +0.027 +0.060 -0.018 +0.002 |
| `raw-ladder-exposures` GATv2 − `raw-ladder-exposures` MLP | -0.0217 | 0.0113 | [-0.048, +0.004] | -1.91 | 0.0108 | 2/9 | -0.068 -0.014 -0.031 +0.026 -0.041 +0.025 -0.010 -0.016 -0.066 |
| `pct-magnitude` GATv2 − `pct-magnitude` MLP | -0.0213 | 0.0094 | [-0.043, +0.000] | -2.26 | 0.0084 | 1/9 | -0.086 -0.003 -0.042 +0.011 -0.014 -0.010 -0.005 -0.019 -0.024 |
| `pct-signed` GATv2 − `pct-signed` MLP | -0.0390 | 0.0147 | [-0.073, -0.005] | -2.66 | 0.0098 | 1/9 | -0.136 -0.009 -0.026 +0.006 -0.036 -0.016 -0.017 -0.034 -0.083 |
| `pct-shuffled` GATv2 − `pct-shuffled` MLP | -0.0133 | 0.0093 | [-0.035, +0.008] | -1.43 | 0.0088 | 3/9 | -0.003 +0.010 -0.020 -0.001 -0.033 +0.006 +0.015 -0.075 -0.019 |
| `pct-constant` GATv2 − `pct-constant` MLP | -0.0310 | 0.0134 | [-0.062, -0.000] | -2.32 | 0.0091 | 2/9 | -0.090 +0.038 -0.017 +0.002 -0.029 -0.014 -0.033 -0.056 -0.080 |
| `raw-magnitude` GATv2 − `raw-signed` GATv2 | +0.0070 | 0.0058 | [-0.006, +0.020] | +1.21 | 0.0056 | 8/9 | +0.001 +0.014 +0.004 -0.017 +0.011 +0.002 +0.002 +0.000 +0.048 |
| `raw-magnitude` GATv2 − `raw-shuffled` GATv2 | -0.0064 | 0.0054 | [-0.019, +0.006] | -1.18 | 0.0039 | 4/9 | -0.019 -0.002 +0.009 -0.015 -0.013 +0.003 +0.002 +0.014 -0.038 |
| `raw-magnitude` GATv2 − `raw-constant-1.0-old` GATv2 | -0.0108 | 0.0085 | [-0.030, +0.009] | -1.26 | 0.0087 | 4/9 | -0.069 +0.007 -0.017 -0.011 +0.004 -0.027 -0.003 +0.002 +0.018 |
| `pct-magnitude` GATv2 − `pct-signed` GATv2 | +0.0178 | 0.0078 | [-0.000, +0.036] | +2.27 | 0.0092 | 8/9 | +0.051 +0.006 -0.016 +0.005 +0.022 +0.007 +0.011 +0.015 +0.059 |
| `pct-magnitude` GATv2 − `pct-shuffled` GATv2 | -0.0080 | 0.0125 | [-0.037, +0.021] | -0.64 | 0.0119 | 3/9 | -0.083 -0.013 -0.022 +0.012 +0.018 -0.015 -0.021 +0.056 -0.005 |
| `pct-magnitude` GATv2 − `pct-constant` GATv2 | +0.0097 | 0.0098 | [-0.013, +0.032] | +0.99 | 0.0090 | 7/9 | +0.005 -0.041 -0.024 +0.009 +0.014 +0.005 +0.027 +0.037 +0.056 |
| `pct-magnitude` GATv2 − `raw-magnitude` GATv2 | +0.0191 | 0.0077 | [+0.001, +0.037] | +2.48 | 0.0066 | 7/9 | +0.054 +0.007 -0.021 +0.034 +0.042 -0.001 +0.026 +0.021 +0.011 |
| `pct-magnitude` MLP − `raw-magnitude` MLP | +0.0091 | 0.0078 | [-0.009, +0.027] | +1.17 | 0.0064 | 7/9 | -0.008 -0.042 +0.028 +0.013 +0.023 +0.013 +0.005 +0.014 +0.038 |
| `pct-constant` GATv2 − `raw-constant-1.0-old` GATv2 | -0.0014 | 0.0097 | [-0.024, +0.021] | -0.14 | 0.0080 | 3/9 | -0.020 +0.055 -0.015 +0.015 +0.031 -0.032 -0.004 -0.015 -0.027 |
| `pct-shuffled` GATv2 − `raw-shuffled` GATv2 | +0.0207 | 0.0141 | [-0.012, +0.053] | +1.47 | 0.0107 | 7/9 | +0.118 +0.018 +0.010 +0.008 +0.011 +0.017 +0.049 -0.022 -0.022 |
| `raw-ladder-macro-state` GATv2 − `raw-ladder-price` GATv2 | +0.0440 | 0.0176 | [+0.003, +0.085] | +2.50 | 0.0117 | 7/9 | +0.119 +0.002 +0.132 +0.020 +0.044 +0.065 -0.019 +0.035 -0.002 |
| `raw-ladder-macro-state` MLP − `raw-ladder-price` MLP | +0.0200 | 0.0172 | [-0.020, +0.060] | +1.16 | 0.0105 | 6/9 | +0.056 +0.016 +0.078 +0.054 -0.018 +0.016 -0.078 +0.074 -0.019 |
| `raw-ladder-exposures` GATv2 − `raw-ladder-macro-state` GATv2 | -0.0058 | 0.0204 | [-0.053, +0.041] | -0.28 | 0.0145 | 4/9 | -0.018 -0.004 -0.010 +0.100 -0.060 +0.007 -0.120 +0.008 +0.044 |
| `raw-ladder-exposures` MLP − `raw-ladder-macro-state` MLP | +0.0183 | 0.0149 | [-0.016, +0.053] | +1.23 | 0.0101 | 7/9 | +0.037 -0.012 +0.007 +0.010 +0.044 +0.010 -0.050 +0.005 +0.113 |
| `raw-magnitude` GATv2 − `raw-ladder-exposures` GATv2 | -0.0124 | 0.0114 | [-0.039, +0.014] | -1.09 | 0.0102 | 3/9 | -0.084 -0.006 +0.023 -0.033 +0.018 -0.009 -0.029 -0.013 +0.022 |
| `raw-magnitude` MLP − `raw-ladder-exposures` MLP | -0.0028 | 0.0073 | [-0.020, +0.014] | -0.39 | 0.0105 | 4/9 | -0.004 +0.031 -0.015 +0.003 +0.010 +0.012 -0.012 -0.003 -0.047 |

#### Runs

| Arm | Parent (sweep) run | Final runs (seeds 0, 1, 2) | git SHA |
| :-- | :-- | :-- | :-- |
| `raw-magnitude` | `f1926a3d144c48eb92abae4a76648f83` | `d24da5f61396439d90b8d0f9b3df5034`, `d60fc91e07aa49f19ed5c1f0e544b56e`, `6d1ded1c75014ed08cfb30aae720fdc7` | `c7a6e2f9b97cfd07249bc7e3477008f5f7684dbe` |
| `raw-signed` | `c95cef2605714385a7730ca75a9628c3` | `3a20f18be592431e825f3bd82b5f3513`, `c6f2eac6a82c437fb7e1d8dd31128e75`, `d1483b1cd5364a4d97c2d962a3528b7b` | `c7a6e2f9b97cfd07249bc7e3477008f5f7684dbe` |
| `raw-shuffled` | `b77552151bbf49e8ac4c0e1e34e1d87e` | `b4d9501807bc48dca2a335e25ad29d70`, `69814f0efef8496f80b35e3e7ad4fc99`, `25d517e4fc294a87878c67054125f5f4` | `c7a6e2f9b97cfd07249bc7e3477008f5f7684dbe` |
| `raw-constant-1.0-old` | `8235ca13b17a4e8dbf19508ce05a8721` | `c7ae90592965455a827197b118e43877`, `5e588e08dca74f1c933bb19f51b2b230`, `0f4e8b73ee8942b2bd93ce71ddb83f6b` | `c7a6e2f9b97cfd07249bc7e3477008f5f7684dbe` |
| `raw-ladder-price` | `c3d29e76200f4cf68af39d6786ada7d3` | `93735c74e399462cbf63e06b4a586fc3`, `b3b3d9d399f540ca88d3172005b8cbb8`, `a2b990515dbe446f8ac48326e72987ff` | `c7a6e2f9b97cfd07249bc7e3477008f5f7684dbe` |
| `raw-ladder-macro-state` | `28ffb5f9189f4b18b36e788f805ca203` | `b6bd525046b84862bfe0cc97318b393d`, `e6bd1ad763f44ef78a9b577fc392389f`, `6855ee47c7dd4cae83782261e76f0e2d` | `c7a6e2f9b97cfd07249bc7e3477008f5f7684dbe` |
| `raw-ladder-exposures` | `95aee944e17744c79787f19fc38ba233` | `0a9a62c3d9c04f96aa2c9a440e5654c0`, `42c722c70dc34a4ead8c2b224484bc34`, `c6edefebdfc54020b2e6bd696bfd5bce` | `c7a6e2f9b97cfd07249bc7e3477008f5f7684dbe` |
| `pct-magnitude` | `cdf2558aa4454426a61a1731dbbfc452` | `dbbdc0e0b30b4e708d389e58c1ead750`, `2f6e9b1dfa0041538ee85523aeb46ad6`, `3c997ddf71d441228e845867f6de023b` | `ecb4a614eebbd3e474e25cee32f93ba6f81f2444` |
| `pct-signed` | `7be39423a0144673859fefed027d44c2` | `7435e5744ea34eb986d5bc688237513c`, `7aa7f19031bd4d2bb65018407fd985be`, `e3c55293d347482fa0cf16f63576837b` | `ecb4a614eebbd3e474e25cee32f93ba6f81f2444` |
| `pct-shuffled` | `de557546dba149f298bb97943e0ea31a` | `737da04b1d6a464da4aa86ce9f81c05e`, `8c76d9e147af457088d7fb01c6a63997`, `7d91875a7a514096a0d8d674f7bd18c9` | `ecb4a614eebbd3e474e25cee32f93ba6f81f2444` |
| `pct-constant` | `d6d26aebf4004151a10231d9b2d647f6` | `ae009e18524f4a67b873cb875fd05cdc`, `e256857f90a440cd89a1a4e392075562`, `7e0af41545fd4440bfccc0f01936af41` | `ecb4a614eebbd3e474e25cee32f93ba6f81f2444` |

### B. Sweep stage 1 (GATv2) on percent scale

Stage 1 (GATv2), parents bcabefc0, 9842bf42; percent scale, magnitude edges, full features. Validation IC per fold is the mean over seeds 0-2; 'Mean' is the mean over folds and seeds (the selection metric, optimistic: best epoch and best of the grid). 'Folds won': folds where this combination has the best mean.

| Rank | ridge | window | hidden | lr | Mean (sd seeds) | Folds won | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 1 | 1000 | 252 | 16 | 0.01 | 0.1398 (0.0061) | 1 | 0.131 | 0.183 | 0.191 | 0.181 | 0.149 | 0.115 | 0.056 | 0.136 | 0.118 |
| 2 | 1000 | 252 | 16 | 0.003 | 0.1395 (0.0065) | 0 | 0.127 | 0.213 | 0.185 | 0.194 | 0.155 | 0.144 | 0.017 | 0.126 | 0.094 |
| 3 | 1000 | 126 | 16 | 0.01 | 0.1334 (0.0107) | 0 | 0.101 | 0.168 | 0.108 | 0.129 | 0.129 | 0.187 | 0.073 | 0.187 | 0.120 |
| 4 | 3000 | 252 | 16 | 0.01 | 0.1308 (0.0125) | 1 | 0.098 | 0.175 | 0.076 | 0.158 | 0.194 | 0.099 | 0.093 | 0.114 | 0.170 |
| 5 | 5000 | 252 | 16 | 0.01 | 0.1307 (0.0137) | 2 | 0.087 | 0.151 | 0.083 | 0.164 | 0.190 | 0.096 | 0.117 | 0.111 | 0.178 |
| 6 | 100 | 252 | 32 | 0.01 | 0.1299 (0.0098) | 1 | 0.133 | 0.233 | 0.132 | 0.146 | 0.145 | 0.150 | 0.056 | 0.078 | 0.095 |
| 7 | 100 | 126 | 16 | 0.01 | 0.1287 (0.0031) | 1 | 0.112 | 0.197 | 0.062 | 0.184 | 0.082 | 0.177 | 0.040 | 0.209 | 0.095 |
| 8 | 100 | 126 | 32 | 0.01 | 0.1279 (0.0054) | 0 | 0.101 | 0.184 | 0.094 | 0.202 | 0.102 | 0.193 | -0.017 | 0.178 | 0.114 |
| 9 | 1000 | 252 | 32 | 0.01 | 0.1274 (0.0059) | 0 | 0.110 | 0.192 | 0.180 | 0.158 | 0.157 | 0.085 | 0.025 | 0.103 | 0.136 |
| 10 | 1000 | 126 | 32 | 0.01 | 0.1266 (0.0022) | 0 | 0.133 | 0.206 | 0.142 | 0.132 | 0.118 | 0.125 | 0.061 | 0.151 | 0.071 |
| 11 | 100 | 252 | 16 | 0.01 | 0.1248 (0.0072) | 0 | 0.129 | 0.226 | 0.142 | 0.151 | 0.080 | 0.160 | -0.018 | 0.087 | 0.166 |
| 12 | 100 | 126 | 16 | 0.003 | 0.1203 (0.0109) | 0 | 0.093 | 0.223 | 0.038 | 0.164 | 0.101 | 0.171 | 0.020 | 0.179 | 0.094 |
| 13 | 10 | 126 | 32 | 0.01 | 0.1183 (0.0123) | 0 | 0.136 | 0.149 | 0.107 | 0.179 | 0.114 | 0.156 | 0.033 | 0.135 | 0.055 |
| 14 | 10 | 126 | 16 | 0.01 | 0.1180 (0.0010) | 0 | 0.125 | 0.169 | 0.111 | 0.129 | 0.112 | 0.184 | 0.006 | 0.120 | 0.105 |
| 15 | 1000 | 252 | 32 | 0.003 | 0.1151 (0.0137) | 0 | 0.045 | 0.215 | 0.189 | 0.149 | 0.135 | 0.098 | 0.046 | 0.097 | 0.061 |
| 16 | 100 | 126 | 32 | 0.003 | 0.1142 (0.0141) | 1 | 0.098 | 0.166 | 0.083 | 0.204 | 0.064 | 0.141 | -0.012 | 0.162 | 0.122 |
| 17 | 10 | 252 | 16 | 0.01 | 0.1141 (0.0059) | 0 | 0.095 | 0.197 | 0.169 | 0.091 | 0.138 | 0.161 | -0.028 | 0.140 | 0.063 |
| 18 | 10 | 126 | 16 | 0.003 | 0.1139 (0.0112) | 2 | 0.154 | 0.186 | 0.087 | 0.109 | 0.085 | 0.223 | 0.005 | 0.113 | 0.063 |
| 19 | 10 | 252 | 32 | 0.01 | 0.1121 (0.0109) | 0 | 0.104 | 0.181 | 0.123 | 0.108 | 0.152 | 0.148 | -0.017 | 0.117 | 0.094 |
| 20 | 1000 | 126 | 32 | 0.003 | 0.1090 (0.0041) | 0 | 0.074 | 0.207 | 0.085 | 0.143 | 0.104 | 0.124 | 0.043 | 0.151 | 0.051 |
| 21 | 100 | 252 | 16 | 0.003 | 0.1090 (0.0160) | 0 | 0.134 | 0.232 | 0.087 | 0.125 | 0.074 | 0.172 | 0.011 | 0.084 | 0.061 |
| 22 | 10 | 252 | 32 | 0.003 | 0.1068 (0.0151) | 0 | 0.138 | 0.189 | 0.153 | 0.101 | 0.071 | 0.144 | -0.001 | 0.105 | 0.062 |
| 23 | 1000 | 126 | 16 | 0.003 | 0.1066 (0.0123) | 0 | 0.036 | 0.179 | 0.039 | 0.158 | 0.114 | 0.147 | 0.074 | 0.158 | 0.055 |
| 24 | 10 | 126 | 32 | 0.003 | 0.1043 (0.0031) | 0 | 0.144 | 0.140 | 0.071 | 0.156 | 0.083 | 0.149 | -0.022 | 0.121 | 0.096 |
| 25 | 100 | 252 | 32 | 0.003 | 0.1024 (0.0031) | 0 | 0.113 | 0.203 | 0.123 | 0.159 | 0.043 | 0.159 | -0.018 | 0.080 | 0.060 |
| 26 | 10 | 252 | 16 | 0.003 | 0.0972 (0.0302) | 0 | 0.070 | 0.197 | 0.105 | 0.100 | 0.107 | 0.165 | 0.001 | 0.128 | 0.001 |

Winner: ridge 1000, window 252, hidden 16, lr 0.01.

One-step neighbours of the winner (one setting changed), paired by fold (seeds averaged):

| Changed | Mean | Winner − neighbour | Folds winner better |
| :-- | --: | --: | --: |
| lr = 0.003 | 0.1395 | +0.0003 ± 0.0076 | 5/9 |
| window = 126 | 0.1334 | +0.0065 ± 0.0161 | 5/9 |
| ridge = 3000 | 0.1308 | +0.0090 ± 0.0170 | 6/9 |
| ridge = 5000 | 0.1307 | +0.0092 ± 0.0184 | 6/9 |
| hidden = 32 | 0.1274 | +0.0124 ± 0.0066 | 6/9 |
| ridge = 100 | 0.1248 | +0.0150 ± 0.0167 | 6/9 |
| ridge = 10 | 0.1141 | +0.0257 ± 0.0151 | 6/9 |

### C. Final runs: sweep winner and ridge edge check

`sweep-main-finish`: GATv2 at the stage-1 winner (ridge 1000, window 252, hidden 16, lr 0.01), MLP tuned in stage 2 (winner hidden 32, dropout 0.1, lr 0.01). `sweep-ridge-edge`: same GATv2 settings with ridge 3000 / 5000 (winner 3000), MLP fixed at hidden 32.

#### Summary (means over seeds 0-2)

| Arm | Model | Val IC (sd seeds) | Test IC | Test ICIR | Sharpe 0 / 3 / 6 bps | Return 0 / 6 bps | imp `edges` | imp `interaction_*` (sum) |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| `sweep-ridge-edge` | GATv2 | 0.131 (0.013) | 0.024 | 0.41 | 0.64 / 0.58 / 0.52 | 11.8% / 9.4% | -0.0002 | +0.0007 |
| `sweep-ridge-edge` | MLP | 0.136 (0.010) | 0.020 | 0.34 | 0.59 / 0.55 / 0.50 | 11.0% / 9.2% | +0.0000 | +0.0030 |
| `sweep-main-finish` | GATv2 | 0.133 (0.024) | 0.010 | 0.16 | 0.63 / 0.57 / 0.50 | 11.8% / 9.3% | +0.0036 | +0.0011 |
| `sweep-main-finish` | MLP | 0.140 (0.010) | 0.014 | 0.24 | 0.66 / 0.62 / 0.57 | 12.7% / 10.8% | +0.0000 | +0.0037 |

#### Validation IC per fold (mean over seeds)

| Arm | Model | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `sweep-ridge-edge` | GATv2 | 0.098 | 0.175 | 0.076 | 0.158 | 0.194 | 0.099 | 0.093 | 0.114 | 0.170 |
| `sweep-ridge-edge` | MLP | 0.166 | 0.066 | 0.155 | 0.202 | 0.198 | 0.094 | 0.114 | 0.096 | 0.133 |
| `sweep-main-finish` | GATv2 | 0.120 | 0.139 | 0.114 | 0.144 | 0.187 | 0.123 | 0.097 | 0.115 | 0.161 |
| `sweep-main-finish` | MLP | 0.169 | 0.112 | 0.124 | 0.192 | 0.203 | 0.108 | 0.125 | 0.081 | 0.144 |

#### Paired validation differences (by fold and seed)

Seeds are averaged within each fold first (they share the fold's data and dates), then the 9 fold-level differences are tested: SE = sd / 3, 95% CI with t(8) = 2.306. 'Naive SE' treats the 27 fold × seed pairs as independent, as the earlier issue comments did; it understates the uncertainty. Folds won: folds with a positive mean difference. Per fold: folds 1-9.

| Comparison | Mean | SE (fold) | 95% CI | t | Naive SE | Folds won | Per fold |
| :-- | --: | --: | :-- | --: | --: | --: | :-- |
| `sweep-ridge-edge` GATv2 − `sweep-ridge-edge` MLP | -0.0050 | 0.0192 | [-0.049, +0.039] | -0.26 | 0.0130 | 4/9 | -0.068 +0.109 -0.079 -0.044 -0.003 +0.004 -0.021 +0.018 +0.037 |
| `sweep-main-finish` GATv2 − `sweep-main-finish` MLP | -0.0063 | 0.0104 | [-0.030, +0.018] | -0.61 | 0.0103 | 4/9 | -0.049 +0.027 -0.010 -0.048 -0.016 +0.015 -0.028 +0.034 +0.017 |

#### Runs

| Arm | Parent (sweep) run | Final runs (seeds 0, 1, 2) | git SHA |
| :-- | :-- | :-- | :-- |
| `sweep-ridge-edge` | `9842bf426315461d96129a360b5ee098` | `d638b5145e28493e86c89513514def8e`, `d89633708b11472aa723cc15d298162a`, `5cae78a62c244830a17e70a3c686a9fb` | `ecb4a614eebbd3e474e25cee32f93ba6f81f2444` |
| `sweep-main-finish` | `5206676eb1eb43958106a862b0111162` | `f679eb8ffaf74e208d05261a629b08e8`, `3f206d09d91c4beeb2d7459d8417b7ac`, `f3126b25096545ed85d344805a3b7cc6` | `ecb4a614eebbd3e474e25cee32f93ba6f81f2444` |

The interrupted main-sweep stage 1 is parent `bcabefc08c344a7e872b11d3bdae9007` (git SHA
`ecb4a614eebbd3e474e25cee32f93ba6f81f2444`). All runs are in the slot's MLflow store,
experiment `macro_sensitivity`, tagged `arm`.
