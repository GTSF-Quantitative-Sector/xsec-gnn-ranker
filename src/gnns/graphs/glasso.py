"""Phase 1 builder: sparse partial correlations of daily returns.

Graphical lasso on each window's returns gives the edges: weight |partial correlation|,
signed value in `edge_attr`.

`neighbor_momentum` adds node columns `nbr_mom_<k>`: each node's neighbors' return over
the last k bars, weighted by partial correlation (`stats.neighbor_momentum`), so a plain
MLP can use the graph's signal and the GNN's gain over it can be measured.

`signed_edges` makes positive and negative partial correlations two edge types, for a
relation-aware model (`rgatv2`), as THGNN does with positive and negative correlation.

`market` picks a series to regress out first. `none` (the default) needs none: partial
correlation conditions each pair on every other node, and together they span the market.
`universe_mean` (leave-one-out mean of the other nodes) is a variant; on small universes
it absorbs any factor a few names share and hides their edge (src/gnns/graphs/CLAUDE.md
has the numbers).

The Phase 2 lead-lag builder takes its candidate leaders from the same estimate, through
`check_params`, `price_panel` and `window_partial_corr`.
"""

import logging
from collections.abc import Sequence
from datetime import datetime

import numpy as np
import polars as pl

from gnns.data.snapshot import GraphSnapshot, add_reverse_edges
from gnns.graphs.base import GraphBuilder
from gnns.graphs.cache import cached_precision
from gnns.graphs.stats import (
    PartialCorr,
    glasso_partial_corr,
    leave_one_out_mean,
    neighbor_momentum,
    residualize,
)

log = logging.getLogger(__name__)

MARKETS = ("none", "universe_mean")


def check_params(window_bars: int, alpha: float, market: str, min_coverage: float) -> None:
    """Raise on settings the estimate can't use."""
    if market not in MARKETS:
        raise ValueError(f"unknown market {market!r}; valid: {list(MARKETS)}")
    if window_bars < 3 or alpha <= 0 or not 0 < min_coverage <= 1:
        raise ValueError("need window_bars >= 3, alpha > 0 and 0 < min_coverage <= 1")


def price_panel(prices: pl.DataFrame, nodes: list[str], column: str = "close") -> np.ndarray:
    """[bars, nodes] of one price column, oldest bar first; NaN where a node has no bar."""
    wide = prices.pivot(on="ticker", index="timestamp", values=column)
    return (
        wide.sort("timestamp")
        .select(
            pl.col(n) if n in wide.columns else pl.lit(None, pl.Float64).alias(n) for n in nodes
        )
        .to_numpy()
        .astype(np.float64)
    )


def window_partial_corr(
    t: datetime, closes: np.ndarray, *, alpha: float, market: str, min_coverage: float
) -> PartialCorr:
    """Graphical lasso partial correlations of the returns in `closes` [bars, nodes]; solves
    go through the disk cache (`gnns.graphs.cache`)."""
    rets = closes[1:] / closes[:-1] - 1
    if market == "universe_mean":
        rets = residualize(rets, leave_one_out_mean(rets))
    est = glasso_partial_corr(rets, alpha, min_coverage, solve=cached_precision)
    if est.solver == "admm-unconverged":
        log.warning("%s: graphical lasso did not converge at alpha=%g", t, alpha)
    return est


class ResidualGlassoBuilder(GraphBuilder):
    def __init__(
        self,
        inputs: dict[str, pl.DataFrame],
        axis: pl.Series,
        *,
        window_bars: int,
        alpha: float,
        market: str = "none",
        min_coverage: float = 0.9,
        neighbor_momentum: Sequence[int] = (),
        signed_edges: bool = False,
    ) -> None:
        check_params(window_bars, alpha, market, min_coverage)
        if any(not 1 <= k <= window_bars for k in neighbor_momentum):
            raise ValueError("neighbor_momentum bars must be between 1 and window_bars")
        if len(set(neighbor_momentum)) != len(neighbor_momentum):
            raise ValueError("neighbor_momentum bars must not repeat")
        self.window_bars = window_bars
        self.alpha = alpha
        self.market = market
        self.min_coverage = min_coverage
        self.neighbor_momentum = list(neighbor_momentum)
        self.signed_edges = signed_edges
        super().__init__(inputs, axis)

    def lookbacks(self) -> dict[str, int | None]:
        # window_bars returns need window_bars + 1 closes.
        return {"prices": self.window_bars + 1, "features": 1}

    def build_at(self, t: datetime, inputs: dict[str, pl.DataFrame]) -> GraphSnapshot:
        feats = inputs["features"].sort("ticker")
        nodes = feats["ticker"].to_list()
        static = [c for c in feats.columns if c not in ("timestamp", "ticker")]
        closes = price_panel(inputs["prices"], nodes)
        est = window_partial_corr(
            t, closes, alpha=self.alpha, market=self.market, min_coverage=self.min_coverage
        )
        # Network momentum columns; a node with no neighbor gets the column's median.
        momentum = [neighbor_momentum(est.pcorr, closes, k) for k in self.neighbor_momentum]
        momentum = [np.where(np.isnan(m), _median_or_zero(m), m) for m in momentum]
        feature_names = static + [f"nbr_mom_{k}" for k in self.neighbor_momentum]
        x = np.column_stack([feats.select(static).to_numpy(), *momentum])

        # Each unordered pair with a nonzero partial correlation, once.
        i, j = np.triu_indices(len(nodes), k=1)
        keep = est.pcorr[i, j] != 0
        i, j = i[keep], j[keep]
        pc = est.pcorr[i, j].astype(np.float32)
        # signed_edges: positive and negative partial correlations as two relations.
        kind = (pc < 0).astype(np.int64) if self.signed_edges else np.zeros(len(pc), np.int64)
        edge_index, edge_weight, edge_type, edge_attr = add_reverse_edges(
            np.stack([i, j]).astype(np.int64),
            np.abs(pc),
            kind,
            np.stack([pc, est.corr[i, j].astype(np.float32)], axis=1),
        )
        n = len(nodes)
        return GraphSnapshot(
            timestamp=t,
            node_ids=np.array(nodes, dtype=str),
            node_type=np.zeros(n, dtype=np.int64),
            node_type_names=("equity",),
            target_mask=np.ones(n, dtype=bool),
            x=x.astype(np.float32),
            feature_names=np.array(feature_names, dtype=str),
            feature_owner=np.zeros(len(feature_names), dtype=np.int64),
            edge_index=edge_index,
            edge_weight=edge_weight,
            edge_type=edge_type,
            edge_type_names=("positive", "negative") if self.signed_edges else ("partial_corr",),
            edge_attr=edge_attr,
            edge_attr_names=np.array(["pcorr", "corr"]),
        )


def _median_or_zero(v: np.ndarray) -> float:
    finite = v[np.isfinite(v)]
    return float(np.median(finite)) if len(finite) else 0.0
