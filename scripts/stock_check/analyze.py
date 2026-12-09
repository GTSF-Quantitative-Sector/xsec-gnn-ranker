"""Compare stock-check runs from their saved predictions: rank IC per date averaged over
seeds, the sector-neutral IC, and the long-only top 10 against the equal-weighted universe.

    python scripts/stock_check/analyze.py RUNS_LOG [RUNS_LOG ...] [A:role-B:role ...]

RUNS_LOG lines are "<label> <seed> <run_id> exit=0" (train.py --label --runs-log). role is
model or baseline: the graph file's model or its matched baseline in that run. Per label
and role: mean IC over seeds (sd across seeds), t of the seed-averaged daily IC, the IC of
the seed ensemble (mean rank across seeds), its sector-neutral IC (ranks demeaned within
sector, tickers.csv) and its top 10's mean forward return minus all names' (gross,
annualized x52, %). A comparison A-B is per seed where both have it, on shared dates, then
averaged over seeds; t is over dates. Search folds only, as training runs never score the
held-out period. Prints aggregates only.
"""

import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from gnns.config import ROOT

HERE = Path(__file__).parent
TOP = 10
SECTORS = pl.read_csv(HERE / "tickers.csv")


def artifacts(run_id: str) -> Path:
    found = list(ROOT.glob(f"mlruns/*/{run_id}/artifacts"))
    if not found:
        raise FileNotFoundError(f"no MLflow artifacts for run {run_id}")
    return found[0]


def daily(preds: pl.DataFrame) -> pl.DataFrame:
    """Per date: rank IC, sector-neutral IC and the top-k excess return."""
    p = preds.filter(pl.col("fwd_return").is_finite() & pl.col("score").is_finite())
    out = p.group_by("timestamp").agg(
        pl.corr("score", "fwd_return", method="spearman").alias("ic"),
        (
            pl.col("fwd_return")
            .sort_by(["score", "ticker"], descending=[True, False])  # ticker breaks ties
            .head(TOP)
            .mean()
            - pl.col("fwd_return").mean()
        ).alias("top"),
    )
    q = (
        p.join(SECTORS, on="ticker", how="left")
        .with_columns(
            pl.col("score").rank().over("timestamp").alias("rs"),
            pl.col("fwd_return").rank().over("timestamp").alias("rf"),
        )
        .with_columns(
            (pl.col("rs") - pl.col("rs").mean().over("timestamp", "sector")).alias("rs"),
            (pl.col("rf") - pl.col("rf").mean().over("timestamp", "sector")).alias("rf"),
        )
    )
    sn = q.group_by("timestamp").agg(pl.corr("rs", "rf").alias("ic_sn"))
    return out.join(sn, on="timestamp").sort("timestamp")


def mean(s: pl.Series) -> float:
    """Mean of a series' finite values (NaN if none)."""
    x = s.to_numpy().astype(float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else math.nan


def t_of(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 2 else math.nan


def main() -> None:
    logs = [a for a in sys.argv[1:] if Path(a).exists()]
    comparisons = [a for a in sys.argv[1:] if a not in logs]
    runs: dict[str, dict[int, str]] = defaultdict(dict)
    for log in logs:
        for line in Path(log).read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            is_run = len(parts) == 4 and re.fullmatch(r"[0-9a-f]{32}", parts[2])
            if is_run and parts[3] == "exit=0":
                runs[parts[0]][int(parts[1])] = parts[2]

    series: dict[tuple[str, str], dict[int, pl.DataFrame]] = defaultdict(dict)
    preds: dict[tuple[str, str], dict[int, pl.DataFrame]] = defaultdict(dict)
    for label, by_seed in runs.items():
        for seed, run_id in by_seed.items():
            art = artifacts(run_id)
            graph = yaml.safe_load((art / "config.yaml").read_text())["graph"]
            for role in ("model", "baseline"):
                p = pl.read_parquet(art / f"predictions_{graph[role]['name']}.parquet")
                series[(label, role)][seed] = daily(p)
                preds[(label, role)][seed] = p

    print(
        f"{'label':22s} {'role':8s} seeds dates  IC (sd over seeds)  t  "
        "| ensemble: IC t, SN-IC t, top-10 %/yr t"
    )
    for (label, role), by_seed in sorted(series.items()):
        seeds = sorted(by_seed)
        per_seed = [mean(by_seed[s]["ic"]) for s in seeds]
        sd = float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else math.nan
        avg = (
            pl.concat([by_seed[s].select("timestamp", "ic") for s in seeds])
            .group_by("timestamp")
            .agg(pl.col("ic").mean())["ic"]
            .to_numpy()
        )
        ens = (
            pl.concat(
                [
                    preds[(label, role)][s].with_columns(pl.col("score").rank().over("timestamp"))
                    for s in seeds
                ]
            )
            .group_by("timestamp", "ticker")
            .agg(pl.col("score").mean(), pl.col("fwd_return").first())
        )
        e = daily(ens)
        print(
            f"{label:22s} {role:8s} {len(seeds):5d} {len(e):5d}  "
            f"{np.mean(per_seed):+.4f} ({sd:.4f}) {t_of(avg):+.2f} | "
            f"{mean(e['ic']):+.4f} {t_of(e['ic'].to_numpy()):+.2f}, "
            f"{mean(e['ic_sn']):+.4f} {t_of(e['ic_sn'].to_numpy()):+.2f}, "
            f"{5200 * mean(e['top']):+.2f} {t_of(e['top'].to_numpy()):+.2f}"
        )

    for comp in comparisons:
        (la, ra), (lb, rb) = (side.split(":") for side in comp.split("-"))
        sa, sb = series[(la, ra)], series[(lb, rb)]
        shared = sorted(set(sa) & set(sb))
        if not shared:
            print(f"{comp}: no shared seeds")
            continue
        for col in ("ic", "ic_sn", "top"):
            diffs, per_seed = [], []
            for s in shared:
                j = (
                    sa[s]
                    .select("timestamp", pl.col(col).alias("a"))
                    .join(sb[s].select("timestamp", pl.col(col).alias("b")), on="timestamp")
                )
                d = j.select("timestamp", (pl.col("a") - pl.col("b")).alias("d"))
                diffs.append(d)
                per_seed.append(mean(d["d"]))
            avg = pl.concat(diffs).group_by("timestamp").agg(pl.col("d").mean())["d"].to_numpy()
            scale = 5200 if col == "top" else 1
            print(
                f"{comp:40s} {col:5s} seeds {len(shared)}: {scale * avg.mean():+.4f} "
                f"(t {t_of(avg):+.2f}), ahead in {sum(x > 0 for x in per_seed)} of {len(shared)}"
            )


if __name__ == "__main__":
    main()
