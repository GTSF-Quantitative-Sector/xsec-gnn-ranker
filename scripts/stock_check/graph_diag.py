"""What the glasso graph looks like on the stock check's stocks: density, the share of
edges joining two stocks of the same sector (against the share random pairs would give),
sign, and how many edges survive from one snapshot to the next.

    python scripts/stock_check/graph_diag.py [path=value ...]

Builds glasso_largecap99's snapshots exactly as a training run does (and fills the solve
cache), with the same overrides as train.py (params.alpha=0.2, params.random_edges=true).
Dates before walk_forward.holdout_start only. Uses no labels. Prints aggregates only.
"""

import csv
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from gnns.config import load_config
from gnns.graphs.build import build_snapshots
from gnns.train.sweep import apply

HERE = Path(__file__).parent


def main() -> None:
    cfg = load_config()
    cfg["graph"] = {
        "name": "glasso_largecap99",
        **yaml.safe_load((HERE / "glasso_largecap99.yaml").read_text()),
    }
    pairs = sys.argv[1:]
    cfg = apply(cfg, {k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in pairs)})
    logging.basicConfig(level=logging.WARNING)
    with open(HERE / "tickers.csv", newline="") as f:
        sector = {row["ticker"]: row["sector"] for row in csv.DictReader(f)}

    rows, seen = [], {}
    for k, s in enumerate(build_snapshots(cfg).snapshots):
        nodes = [str(n) for n in s.node_ids]
        src, dst = s.edge_index
        one_way = src < dst
        edges = {(nodes[a], nodes[b]) for a, b in zip(src[one_way], dst[one_way], strict=True)}
        n = len(nodes)
        counts = np.array(list(pl.Series([sector[t] for t in nodes]).value_counts()["count"]))
        week, month = seen.get(k - 1), seen.get(k - 4)
        seen[k] = edges
        rows.append(
            {
                "t": s.timestamp,
                "degree": 2 * len(edges) / n,
                "same_sector": np.mean([sector[a] == sector[b] for a, b in edges])
                if edges
                else None,
                "chance": float((counts * (counts - 1)).sum() / (n * (n - 1))),
                "positive": float(np.mean(s.edge_attr[one_way, 0] > 0)) if edges else None,
                "kept_1": len(edges & week) / len(edges) if edges and week is not None else None,
                "kept_4": len(edges & month) / len(edges) if edges and month is not None else None,
            }
        )
    df = pl.DataFrame(rows).filter(pl.col("t").dt.date() < cfg["walk_forward"]["holdout_start"])
    summary = df.select(
        pl.len().alias("snapshots"),
        pl.col("degree").mean().round(2).alias("neighbors per stock"),
        pl.col("degree").quantile(0.1).round(1).alias("p10"),
        pl.col("degree").quantile(0.9).round(1).alias("p90"),
        pl.col("same_sector").mean().round(3).alias("same sector"),
        pl.col("chance").mean().round(3).alias("chance"),
        pl.col("positive").mean().round(3).alias("positive"),
        pl.col("kept_1").mean().round(3).alias("kept after 1 snapshot"),
        pl.col("kept_4").mean().round(3).alias("kept after 4"),
    ).to_dicts()[0]
    print(f"glasso_largecap99 {pairs}: {summary}")
    by_year = (
        df.group_by(pl.col("t").dt.year().alias("year"))
        .agg(pl.col("degree").mean().round(1), pl.col("same_sector").mean().round(2))
        .sort("year")
    )
    print("by year (year, neighbors, same sector):", by_year.rows())


if __name__ == "__main__":
    main()
