"""Phase 2 builder: candidate leaders from Phase 1's graph, plus each node's recent bars.

Edges are candidates, not answers. Each node gets its `top_n` strongest partial
correlations from Phase 1's graphical lasso estimate on the same window, as directed edges
leader -> follower (`edge_index[0]` is the candidate leader). The `leadlag` model
(`gnns.train.models`) picks, at every snapshot, which candidates lead and at which lag.

Node columns: the construction's `features`, then each channel's last `seq_bars` bars,
named `<channel>_<k>` with `k = 0` the bar ending at t (`sequence_columns`). The Dataset
scales them like any feature (`normalize` across nodes, so bar by bar).
"""

import warnings
from collections.abc import Sequence
from datetime import datetime

import numpy as np
import polars as pl

from gnns.data.snapshot import GraphSnapshot
from gnns.graphs.base import GraphBuilder
from gnns.graphs.glasso import check_params, price_panel, window_partial_corr
from gnns.graphs.stats import date_rng, lead_lag_signal

# ret: close to close. open, high, low: relative to the bar's close. volume: log volume
# minus its mean over the node's window, so ranking it across nodes does not rank size.
CHANNELS = ("ret", "open", "high", "low", "volume")
SEQ_BARS = 10
# With params.lead_lag_signal: the statistical lead-lag baseline (stats.lead_lag_signal),
# placed before the sequence columns: the follower's signal and its typical best lag.
SIGNAL_COLUMNS = ("ll_signal", "ll_lag")


def sequence_columns(channels: Sequence[str], seq_bars: int) -> list[str]:
    """Sequence column names, channel by channel, newest bar first."""
    return [f"{c}_{k}" for c in channels for k in range(seq_bars)]


class LeadLagBuilder(GraphBuilder):
    @classmethod
    def check_config(cls, cfg: dict) -> None:
        """Sequence models read the last `channels x seq_bars` model columns as the
        sequence, so `extra_model_features` and their specs must match `params`."""
        graph = cfg["graph"]
        params = graph.get("params", {})
        seq_bars = params.get("seq_bars", SEQ_BARS)
        n_channels = len(params.get("channels", CHANNELS))
        expected = sequence_columns(params.get("channels", CHANNELS), seq_bars)
        listed = graph.get("extra_model_features", [])
        head, tail = listed[: len(listed) - len(expected)], listed[len(listed) - len(expected) :]
        roles = [
            r for r in ("model", "baseline") if {"seq_bars", "channels"} & graph.get(r, {}).keys()
        ]
        if (listed or roles) and (
            tail != expected or not set(head) <= set(SIGNAL_COLUMNS) or len(set(head)) < len(head)
        ):
            raise ValueError(
                "lead_lag: extra_model_features must end with the sequence columns, in this "
                f"order: [{', '.join(expected)}]; before them only {list(SIGNAL_COLUMNS)}"
            )
        if head and not params.get("lead_lag_signal"):
            raise ValueError(f"lead_lag: {head} need params.lead_lag_signal (lags to scan)")
        for role in roles:
            spec = graph[role]
            if spec.get("seq_bars") != seq_bars or spec.get("channels") != n_channels:
                raise ValueError(
                    f"lead_lag: {role} needs seq_bars: {seq_bars} and channels: {n_channels}, "
                    "to match params"
                )

    def __init__(
        self,
        inputs: dict[str, pl.DataFrame],
        axis: pl.Series,
        *,
        window_bars: int,
        alpha: float,
        top_n: int,
        market: str = "none",
        min_coverage: float = 0.9,
        seq_bars: int = SEQ_BARS,
        channels: Sequence[str] = CHANNELS,
        lead_lag_signal: int = 0,
        random_candidates: bool = False,
    ) -> None:
        check_params(window_bars, alpha, market, min_coverage)
        if top_n < 1 or seq_bars < 1:
            raise ValueError("need top_n >= 1 and seq_bars >= 1")
        if not 0 <= lead_lag_signal < window_bars:
            raise ValueError("lead_lag_signal (lags to scan) must be 0 (off) to window_bars - 1")
        if unknown := sorted(set(channels) - set(CHANNELS)):
            raise ValueError(f"unknown channels {unknown}; valid: {list(CHANNELS)}")
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("channels must be a non-empty list without repeats")
        self.window_bars, self.alpha, self.market = window_bars, alpha, market
        self.min_coverage, self.top_n = min_coverage, top_n
        self.seq_bars, self.channels = seq_bars, list(channels)
        self.lead_lag_signal = lead_lag_signal
        self.random_candidates = random_candidates
        super().__init__(inputs, axis)

    def lookbacks(self) -> dict[str, int | None]:
        # window_bars returns for graphical lasso, seq_bars for the sequences; each needs
        # one more close.
        return {"prices": max(self.window_bars, self.seq_bars) + 1, "features": 1}

    def build_at(self, t: datetime, inputs: dict[str, pl.DataFrame]) -> GraphSnapshot:
        feats = inputs["features"].sort("ticker")
        nodes = feats["ticker"].to_list()
        static = [c for c in feats.columns if c not in ("timestamp", "ticker")]
        prices = inputs["prices"]
        closes = price_panel(prices, nodes)
        est = window_partial_corr(
            t,
            closes[-(self.window_bars + 1) :],
            alpha=self.alpha,
            market=self.market,
            min_coverage=self.min_coverage,
        )
        src, dst = self._candidates(est.pcorr)
        pc, cr = est.pcorr[src, dst], est.corr[src, dst]
        if self.random_candidates:
            # The control: each follower gets as many candidates, drawn at random from the
            # other nodes; each keeps the edge columns of the candidate it replaces.
            src = _random_leaders(src, dst, len(nodes), date_rng(t))
        signal: list[np.ndarray] = []
        if self.lead_lag_signal:
            window = closes[-(self.window_bars + 1) :]
            rets = window[1:] / window[:-1] - 1
            columns = lead_lag_signal(rets, src, dst, self.lead_lag_signal)
            signal = [np.where(np.isnan(v), _median(v), v)[:, None] for v in columns]
        names = (
            static
            + (list(SIGNAL_COLUMNS) if signal else [])
            + sequence_columns(self.channels, self.seq_bars)
        )
        x = np.concatenate(
            [feats.select(static).to_numpy(), *signal, self._sequences(prices, nodes, closes)],
            axis=1,
        )
        n = len(nodes)
        return GraphSnapshot(
            timestamp=t,
            node_ids=np.array(nodes, dtype=str),
            node_type=np.zeros(n, dtype=np.int64),
            node_type_names=("equity",),
            target_mask=np.ones(n, dtype=bool),
            x=x.astype(np.float32),
            feature_names=np.array(names, dtype=str),
            feature_owner=np.zeros(len(names), dtype=np.int64),
            edge_index=np.stack([src, dst]),
            edge_weight=np.abs(pc).astype(np.float32),
            edge_type=np.zeros(len(src), dtype=np.int64),
            edge_type_names=("candidate_leader",),
            edge_attr=np.stack([pc, cr], axis=1).astype(np.float32),
            edge_attr_names=np.array(["pcorr", "corr"]),
        )

    def _candidates(self, pcorr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(leaders, followers): each node's `top_n` largest nonzero |pcorr|, ties broken
        by node order. A node with fewer nonzero partial correlations keeps fewer."""
        strength = np.abs(pcorr)
        src, dst = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
        for i, row in enumerate(strength):
            nbrs = np.flatnonzero(row)
            nbrs = nbrs[np.argsort(-row[nbrs], kind="stable")][: self.top_n]
            src.append(nbrs.astype(np.int64))
            dst.append(np.full(len(nbrs), i, dtype=np.int64))
        return np.concatenate(src), np.concatenate(dst)

    def _sequences(self, prices: pl.DataFrame, nodes: list[str], closes: np.ndarray) -> np.ndarray:
        """[nodes, channels * seq_bars] in `sequence_columns` order. A missing value (no bar,
        or no previous close for `ret`) gets the bar's median across nodes, 0 if none."""
        bars = self.seq_bars
        close = _last(closes, bars + 1)
        blocks = []
        for c in self.channels:
            if c == "ret":
                v = close[1:] / close[:-1] - 1
            elif c == "volume":
                v = np.log1p(_last(price_panel(prices, nodes, "volume"), bars))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # a node with no volume
                    v = v - np.nanmean(v, axis=0)
            else:
                v = _last(price_panel(prices, nodes, c), bars) / close[1:] - 1
            blocks.append(v[::-1].T)  # [nodes, bars], newest first
        seq = np.concatenate(blocks, axis=1)
        seq[~np.isfinite(seq)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a column no node has
            median = np.nanmedian(seq, axis=0)
        return np.where(np.isnan(seq), np.nan_to_num(median), seq)


def _random_leaders(
    src: np.ndarray, dst: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """New leaders for the edges `src -> dst`: per follower, as many distinct other nodes
    as it had candidates, drawn at random (edges stay grouped and ordered by follower)."""
    out = src.copy()
    for f in np.unique(dst):
        slots = np.flatnonzero(dst == f)
        others = np.delete(np.arange(n), f)
        out[slots] = rng.choice(others, size=len(slots), replace=False)
    return out


def _median(v: np.ndarray) -> float:
    """Median of the finite values, 0 if none (the fill for nodes without candidates)."""
    finite = v[np.isfinite(v)]
    return float(np.median(finite)) if len(finite) else 0.0


def _last(a: np.ndarray, rows: int) -> np.ndarray:
    """The last `rows` rows of `a`, padded with NaN rows at the start if it has fewer."""
    pad = np.full((max(rows - len(a), 0), a.shape[1]), np.nan)
    return np.concatenate([pad, a[-rows:]])
