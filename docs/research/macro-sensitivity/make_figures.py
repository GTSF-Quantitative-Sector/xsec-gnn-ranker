"""Seed-combined figures for the #22 write-up: one line per model = mean over the three
seeds' final runs, shaded band = range across seeds. Test periods of the 9 search folds
only (2015-2023); held-out folds are never scored.

Reads the final runs from the slot's MLflow store (`mlflow.db`). Run from the repo root
with the env active:

    python docs/research/macro-sensitivity/make_figures.py <final run id> <final run id> ...
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import polars as pl

from gnns.config import mlflow_tracking_uri
from gnns.eval.metrics import daily_ic

OUT = Path(__file__).parent / "figures"
MODELS = {"gatv2": ("GATv2", "#257de0"), "mlp": ("Matched MLP", "#f47230")}  # categorical 1, 2
REF = "#8c8c8c"  # references (SPY, equal weight) are neutral, not series hues
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
COST_BPS = 3  # middle of the backtest's 0 / 3 / 6 bps per side

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

runs = sys.argv[1:]
client = mlflow.MlflowClient(mlflow_tracking_uri())


def load(run: str, name: str) -> pl.DataFrame:
    return pl.read_parquet(client.download_artifacts(run, name))


def band(ax, x, ys: np.ndarray, color: str, label: str, ends: list) -> None:
    """Mean line (2px) with the range across seeds shaded; queues a direct end label."""
    mean = ys.mean(axis=0)
    ax.fill_between(x, ys.min(axis=0), ys.max(axis=0), color=color, alpha=0.18, linewidth=0)
    ax.plot(x, mean, color=color, linewidth=2, label=label)
    ends.append((x[-1], mean[-1], f"{label}  {mean[-1]:.2f}", TEXT))


def end_labels(ax, ends: list) -> None:
    """Direct labels at the right edge, spread apart so they never overlap; a thin leader
    joins each label to its line's end when it had to move."""
    lo, hi = ax.get_ylim()
    gap = 0.065 * (hi - lo)
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):  # push up from the bottom
        ys[i] = max(ys[i], ys[i - 1] + gap)
    over = ys[-1] - (hi - gap / 2) if ys else 0
    if over > 0:  # keep inside the axes
        ys = [y - over for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
    for (x, y, text, color), ly in zip(ends, ys, strict=True):
        ax.annotate(
            text,
            (x, y),
            xytext=(14, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=10,
            annotation_clip=False,
            arrowprops=None if abs(ly - y) < 1e-9 else dict(arrowstyle="-", color=GRID, lw=0.8),
        )
        ax.texts[-1].xyann = (14, (ly - y) / (hi - lo) * ax.bbox.height * 72 / ax.figure.dpi)


def title(ax, head: str, sub: str) -> None:
    ax.set_title(f"{head}\n", loc="left", fontsize=13, color=TEXT, fontweight="bold")
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=TEXT_2)


def finish(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    print(f"wrote {OUT / name}")


SUB = "Mean of seeds 0-2 (line) and range across seeds (band); test years of the 9 search folds"

# 1. Cumulative rank IC.
fig, ax = plt.subplots(figsize=(10, 4.8))
ends: list = []
for key, (label, color) in MODELS.items():
    curves, dates = [], None
    for r in runs:
        ic = daily_ic(load(r, f"predictions_{key}.parquet")).sort("timestamp")
        dates = ic["timestamp"].to_list()
        curves.append(np.cumsum(ic["ic"].to_numpy()))
    band(ax, dates, np.array(curves), color, label, ends)
ax.axhline(0, color=TEXT_2, linewidth=0.8)
end_labels(ax, ends)
ax.set_ylabel("Cumulative rank IC (sum of weekly ICs)")
title(ax, "Cumulative rank IC, GATv2 vs matched MLP", SUB)
ax.legend(frameon=False, loc="upper left")
finish(fig, "cumulative_ic.png")

# 2. Equity of the top-3 long-only portfolio, net of costs, with references.
fig, ax = plt.subplots(figsize=(10, 4.8))
refs = None
ends = []
for key, (label, color) in MODELS.items():
    curves = []
    for r in runs:
        b = load(r, f"backtest/rebalances_{key}.parquet").sort("timestamp")
        net = b["gross"].to_numpy() - COST_BPS * 1e-4 * b["traded"].to_numpy()
        curves.append(np.cumprod(1 + net))
        refs = b
    band(ax, refs["timestamp"].to_list(), np.array(curves), color, label, ends)
assert refs is not None
for col, label, style in (("benchmark", "SPY", "--"), ("universe", "Equal weight, 11 ETFs", ":")):
    eq = np.cumprod(1 + refs[col].cast(pl.Float64).to_numpy())
    ax.plot(refs["timestamp"].to_list(), eq, color=REF, linewidth=1.6, linestyle=style, label=label)
    ends.append((refs["timestamp"][-1], eq[-1], f"{label}  {eq[-1]:.2f}", TEXT_2))
end_labels(ax, ends)
ax.set_ylabel("Growth of $1")
title(ax, f"Top-3 long-only, net of {COST_BPS} bps per side", SUB + "; weekly rebalance")
ax.legend(frameon=False, loc="upper left")
finish(fig, "equity_top3.png")

# 3. Mean test IC per fold (= per test year), seeds as dots.
fig, ax = plt.subplots(figsize=(10, 4.4))
width = 0.38
for i, (key, (label, color)) in enumerate(MODELS.items()):
    per_seed = []
    for r in runs:
        p = load(r, f"predictions_{key}.parquet")
        ic = daily_ic(p).join(p.select("timestamp", "fold").unique(), on="timestamp")
        per_seed.append(ic.group_by("fold").agg(pl.col("ic").mean()).sort("fold")["ic"].to_numpy())
    per_seed = np.array(per_seed)
    x = np.arange(per_seed.shape[1]) + (i - 0.5) * (width + 0.02)  # 2-unit gap between bars
    ax.bar(x, per_seed.mean(axis=0), width=width, color=color, label=label, zorder=2)
    for s in per_seed:
        ax.scatter(x, s, s=14, color=TEXT, zorder=3, linewidths=0)
ax.axhline(0, color=TEXT_2, linewidth=0.8)
ax.set_xticks(np.arange(per_seed.shape[1]), [str(2015 + k) for k in range(per_seed.shape[1])])
ax.set_xlabel("Test year (search fold)")
ax.set_ylabel("Mean weekly rank IC")
title(ax, "Test IC by year", "Bars: mean of seeds 0-2; dots: each seed")
ax.legend(frameon=False, loc="upper right")
finish(fig, "ic_by_year.png")
