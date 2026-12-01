"""Raw factor ICs on the stock check's stocks, no training: does a stock's return relative
to its graph neighbors reverse, and are glasso neighbors better peers than random ones or
the stock's sector?

    python scripts/stock_check/factor_study.py

Dates before walk_forward.holdout_start only. Labels as in training: open[t+1] to
open[t+1+h]. Peer-relative return dev_<kind>_k = momentum_k minus the peers' k-bar return:
glasso neighbors (pcorr-weighted, as `nbr_mom_<k>`), random neighbors with the same degrees
(`random_edges`), or the other stocks of its sector. Also the long-only top 10 of each
reversal signal against the equal-weighted universe. Prints aggregates only.
"""

import logging
import math
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from gnns.config import load_config
from gnns.data.labels import forward_returns
from gnns.graphs.build import build_snapshots
from gnns.train.sweep import apply

HERE = Path(__file__).parent
KS = [1, 5, 20]
FEATURES = [{"name": "momentum", "bars": k} for k in (1, 5, 20, 60)] + [
    {"name": "volatility", "bars": 20}
]


def t_of(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def snapshot_frame(cfg: dict, random_edges: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Every snapshot's node columns as one long table, and the prices they came from."""
    built = build_snapshots(
        apply(
            cfg,
            {
                "features.list": FEATURES,
                "params.neighbor_momentum": KS,
                "params.random_edges": random_edges,
            },
        )
    )
    frames = [
        pl.DataFrame(
            {
                "timestamp": [s.timestamp] * len(s.node_ids),
                "ticker": [str(n) for n in s.node_ids],
                **{str(name): s.x[:, i] for i, name in enumerate(s.feature_names)},
            }
        )
        for s in built.snapshots
    ]
    return pl.concat(frames), built.prices


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    cfg["graph"] = {
        "name": "glasso_largecap99",
        **yaml.safe_load((HERE / "glasso_largecap99.yaml").read_text()),
    }
    holdout = cfg["walk_forward"]["holdout_start"]
    glasso, prices = snapshot_frame(cfg, False)
    rnd, _ = snapshot_frame(cfg, True)
    labels = forward_returns(prices, cfg["horizon_bars"]).select(
        "timestamp", "ticker", "fwd_return"
    )
    df = (
        glasso.join(
            rnd.select(
                "timestamp", "ticker", *[pl.col(f"nbr_mom_{k}").alias(f"rnd_{k}") for k in KS]
            ),
            on=["timestamp", "ticker"],
        )
        .join(labels, on=["timestamp", "ticker"])
        .join(pl.read_csv(HERE / "tickers.csv"), on="ticker")
        .filter(pl.col("timestamp").dt.date() < holdout, pl.col("fwd_return").is_finite())
    )
    for k in KS:
        m = pl.col(f"momentum_{k}")
        sector_others = (m.sum().over("timestamp", "sector") - m) / (
            pl.len().over("timestamp", "sector") - 1
        )
        df = df.with_columns(
            (m - pl.col(f"nbr_mom_{k}")).alias(f"dev_glasso_{k}"),
            (m - pl.col(f"rnd_{k}")).alias(f"dev_random_{k}"),
            (m - sector_others).alias(f"dev_sector_{k}"),
        )
    factors = (
        [f"momentum_{k}" for k in (1, 5, 20, 60)]
        + ["volatility_20"]
        + [f"nbr_mom_{k}" for k in KS]
        + [f"{kind}_{k}" for k in KS for kind in ("dev_glasso", "dev_random", "dev_sector")]
    )
    daily = (
        df.group_by("timestamp")
        .agg([pl.corr(f, "fwd_return", method="spearman").alias(f) for f in factors])
        .sort("timestamp")
    )
    print(f"{len(daily)} weekly dates before {holdout}, {df['ticker'].n_unique()} stocks")
    for f in factors:
        x = daily[f].to_numpy()
        print(f"{f:16s} IC {np.nanmean(x):+.4f} (t {t_of(x):+.2f})")
    for k in KS:
        g, r, s = (
            daily[f"{kind}_{k}"].to_numpy() for kind in ("dev_glasso", "dev_random", "dev_sector")
        )
        print(
            f"k={k}: glasso minus random {np.nanmean(g - r):+.4f} (t {t_of(g - r):+.2f}), "
            f"glasso minus sector {np.nanmean(g - s):+.4f} (t {t_of(g - s):+.2f})"
        )
    for lo, hi in (("2010-01-01", "2016-12-31"), ("2017-01-01", "2023-12-31")):
        part = daily.filter(
            pl.col("timestamp")
            .dt.date()
            .is_between(pl.lit(lo).str.to_date(), pl.lit(hi).str.to_date())
        )
        x = part["dev_glasso_1"].to_numpy()
        print(f"{lo[:4]} to {hi[:4]}: dev_glasso_1 IC {np.nanmean(x):+.4f} (t {t_of(x):+.2f})")
    signals = ["momentum_1", "dev_glasso_1", "dev_sector_1", "dev_random_1", "dev_glasso_5"]
    tops = df.group_by("timestamp").agg(
        [
            (
                pl.col("fwd_return").sort_by(name, descending=False).head(10).mean()
                - pl.col("fwd_return").mean()
            ).alias(name)
            for name in signals
        ]
    )
    print("long-only top 10 (lowest value of each signal) minus equal weight, %/yr gross (t):")
    for name in signals:
        x = tops[name].to_numpy()
        print(f"  -{name}: {52 * 100 * np.nanmean(x):+.2f} (t {t_of(x):+.2f})")


if __name__ == "__main__":
    main()
