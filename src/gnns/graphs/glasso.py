"""Phase 1 builder: sparse partial correlations of daily returns.

Graphical lasso on each window's returns gives the edges: weight |partial correlation|,
signed value in `edge_attr`.

`neighbor_momentum` adds node columns `nbr_mom_<k>`: each node's neighbors' return over
the last k bars, weighted by partial correlation (`stats.neighbor_momentum`), so a plain
MLP can use the graph's signal and the GNN's gain over it can be measured.

`signed_edges` makes positive and negative partial correlations two edge types, for a
relation-aware model (`rgatv2`), as THGNN does with positive and negative correlation.

`persist_windows` > 1 keeps only edges that are also nonzero in at least `persist_min` of
the last `persist_windows` windows (`persist_step` bars apart, the current one included):
sparse graphical lasso graphs change a lot from window to window.

`centrality` adds node columns `cent_<kind>` (degree, strength, eigenvector) from the
graph's edges (`stats.centrality`): a node's place in the network as a feature.

`peer_deviation` adds node columns `peer_dev_<k>`: the node's own k-bar return minus its
neighbors' (the `nbr_mom_<k>` weighting), so its graph peers serve as the benchmark a
return is measured against. A stock's return relative to its most correlated peers tends
to reverse (Chen, Chen, Chen and Li 2019), and a GATv2 layer, a weighted average of a node
and its neighbors, cannot form that difference itself.

`random_edges` is the control for all of the above: each date's edges are rewired at random,
keeping every node's degree and the set of edge values (`stats.rewire_edges`). A model that
does as well on it gains nothing from which names are linked.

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
    CENTRALITY,
    PartialCorr,
    centrality,
    date_rng,
    glasso_partial_corr,
    leave_one_out_mean,
    neighbor_momentum,
    residualize,
    rewire_edges,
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
        persist_windows: int = 1,
        persist_min: int = 1,
        persist_step: int = 5,
        centrality: Sequence[str] = (),
        random_edges: bool = False,
        peer_deviation: Sequence[int] = (),
    ) -> None:
        check_params(window_bars, alpha, market, min_coverage)
        for name, ks in (
            ("neighbor_momentum", neighbor_momentum),
            ("peer_deviation", peer_deviation),
        ):
            if any(not 1 <= k <= window_bars for k in ks):
                raise ValueError(f"{name} bars must be between 1 and window_bars")
            if len(set(ks)) != len(ks):
                raise ValueError(f"{name} bars must not repeat")
        self.peer_deviation = list(peer_deviation)
        if not 1 <= persist_min <= persist_windows or persist_step < 1:
            raise ValueError("need 1 <= persist_min <= persist_windows and persist_step >= 1")
        if unknown := sorted(set(centrality) - set(CENTRALITY)):
            raise ValueError(f"unknown centrality {unknown}; valid: {list(CENTRALITY)}")
        if len(set(centrality)) != len(centrality):
            raise ValueError("centrality kinds must not repeat")
        self.centrality = list(centrality)
        self.window_bars = window_bars
        self.alpha = alpha
        self.market = market
        self.min_coverage = min_coverage
        self.neighbor_momentum = list(neighbor_momentum)
        self.signed_edges = signed_edges
        self.persist_windows, self.persist_min = persist_windows, persist_min
        self.persist_step = persist_step
        self.random_edges = random_edges
        super().__init__(inputs, axis)

    def lookbacks(self) -> dict[str, int | None]:
        # window_bars returns need window_bars + 1 closes. Persistence adds the earlier
        # windows, each persist_step bars before the next, and the node sets on their dates.
        extra = (self.persist_windows - 1) * self.persist_step
        return {"prices": self.window_bars + extra + 1, "features": extra + 1}

    def build_at(self, t: datetime, inputs: dict[str, pl.DataFrame]) -> GraphSnapshot:
        feats = inputs["features"].filter(pl.col("timestamp") == t).sort("ticker")
        nodes = feats["ticker"].to_list()
        static = [c for c in feats.columns if c not in ("timestamp", "ticker")]
        closes = price_panel(inputs["prices"], nodes)
        est = self._estimate(t, closes, 0)
        pcorr = est.pcorr
        if self.persist_windows > 1:
            # Keep an edge only if it is also in enough of the earlier windows (all end by t).
            seen = (pcorr != 0).astype(np.int64)
            for back in range(1, self.persist_windows):
                seen += self._earlier_edges(inputs, nodes, back * self.persist_step)
            pcorr = np.where(seen >= self.persist_min, pcorr, 0.0)

        # Each unordered pair with a nonzero partial correlation, once.
        i, j = np.triu_indices(len(nodes), k=1)
        keep = pcorr[i, j] != 0
        i, j = i[keep], j[keep]
        pc, cr = pcorr[i, j], est.corr[i, j]
        if self.random_edges:
            # The control: same degrees and values, random pairs; columns follow the graph.
            i, j = rewire_edges(i, j, date_rng(t))
            pcorr = np.zeros_like(pcorr)
            pcorr[i, j] = pc
            pcorr[j, i] = pc

        # Network momentum columns; a node with no neighbor gets the column's median.
        momentum = [neighbor_momentum(pcorr, closes, k) for k in self.neighbor_momentum]
        momentum = [np.where(np.isnan(m), _median_or_zero(m), m) for m in momentum]
        # Peer-relative return: the node's own k-bar return minus its neighbors'
        # (pcorr-weighted, as network momentum); a node without one gets the column's median.
        deviation = [
            closes[-1] / closes[-1 - k] - 1 - neighbor_momentum(pcorr, closes, k)
            for k in self.peer_deviation
        ]
        deviation = [np.where(np.isnan(d), _median_or_zero(d), d) for d in deviation]
        centralities = [centrality(pcorr, kind, est.used) for kind in self.centrality]
        feature_names = (
            static
            + [f"nbr_mom_{k}" for k in self.neighbor_momentum]
            + [f"peer_dev_{k}" for k in self.peer_deviation]
            + [f"cent_{kind}" for kind in self.centrality]
        )
        x = np.column_stack([feats.select(static).to_numpy(), *momentum, *deviation, *centralities])

        pc = pc.astype(np.float32)
        # signed_edges: positive and negative partial correlations as two relations.
        kind = (pc < 0).astype(np.int64) if self.signed_edges else np.zeros(len(pc), np.int64)
        edge_index, edge_weight, edge_type, edge_attr = add_reverse_edges(
            np.stack([i, j]).astype(np.int64),
            np.abs(pc),
            kind,
            np.stack([pc, cr.astype(np.float32)], axis=1),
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

    def _earlier_edges(
        self, inputs: dict[str, pl.DataFrame], nodes: list[str], back: int
    ) -> np.ndarray:
        """[nodes, nodes] bool: whether each pair counts as linked in the window `back`
        bars before t. That window is estimated on its own date's node set, exactly as that
        date's snapshot was, so when `back` is a multiple of `horizon_bars` the solve is a
        cache hit even after nodes joined or left. A pair with a node that wasn't eligible
        then counts as linked: it is judged only on windows where both were nodes, so a
        stock that just joined the universe keeps today's edges rather than losing all of
        them until it has been a member for the whole persistence span."""
        n = len(nodes)
        out = np.ones((n, n), dtype=bool)
        dates = inputs["prices"]["timestamp"].unique().sort()
        if back >= len(dates):
            return out
        day = dates[len(dates) - 1 - back]
        then = inputs["features"].filter(pl.col("timestamp") == day)["ticker"].sort().to_list()
        if not then:
            return out
        est = self._estimate(day, price_panel(inputs["prices"], then), back)
        pos = {k: i for i, k in enumerate(then)}
        here = np.array([k in pos for k in nodes], dtype=bool)
        idx = np.array([pos[k] for k in nodes if k in pos], dtype=np.int64)
        out[np.ix_(here, here)] = est.pcorr[np.ix_(idx, idx)] != 0
        return out

    def _estimate(self, t: datetime, closes: np.ndarray, back: int) -> PartialCorr:
        """The estimate on the window ending `back` bars before the last row of `closes`."""
        end = len(closes) - back
        return window_partial_corr(
            t,
            closes[max(end - self.window_bars - 1, 0) : end],
            alpha=self.alpha,
            market=self.market,
            min_coverage=self.min_coverage,
        )


def _median_or_zero(v: np.ndarray) -> float:
    finite = v[np.isfinite(v)]
    return float(np.median(finite)) if len(finite) else 0.0
