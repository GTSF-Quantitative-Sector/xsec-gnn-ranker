"""No edges: each stock described by its own characteristics only.

For models that score stocks independently (an MLP, a linear ranker), run through the same
pipeline as the graph constructions. Adds size, liquidity, abnormal volume and market-risk
columns to the graph file's price features (docs/graphs/sp500_mlp.md).
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from gnns.data import store
from gnns.data.snapshot import GraphSnapshot
from gnns.graphs.base import GraphBuilder
from gnns.graphs.stats import market_model

COLUMNS = ("log_mktcap", "turnover", "amihud", "abn_volume", "beta_spy", "idio_vol")
SOURCES = ("universe", "market")


class FeaturesOnlyBuilder(GraphBuilder):
    """Nodes are the eligible stocks; `COLUMNS` are raw per-stock values (the Dataset scales
    them across stocks), missing ones filled with their median at t like the FeatureEngine's.

    Sources: `universe`, a membership universe's table (dollar volume, adv, market cap), and
    `market`, the price dataset and `ticker` betas are measured against.
    """

    @classmethod
    def check_config(cls, cfg: dict) -> None:
        graph = cfg["graph"]
        sources = graph.get("sources") or {}
        if missing := [s for s in SOURCES if s not in sources]:
            raise ValueError(f"features_only needs sources {missing} in its graph file")
        expected = f"{graph['universe']}/universe"
        if sources["universe"]["path"] != expected:
            raise ValueError(
                f"sources.universe.path must be the graph universe's table, {expected!r}, "
                f"got {sources['universe']['path']!r}"
            )

    @classmethod
    def load_sources(cls, root: Path, sources: dict) -> dict[str, tuple[pl.DataFrame, dict]]:
        table, table_manifest = store.open(root / sources["universe"]["path"])
        prices, market_manifest = store.open(root / sources["market"]["path"])
        ticker = sources["market"]["ticker"]
        market = prices.filter(pl.col("ticker") == ticker).select("timestamp", "close").collect()
        if market.is_empty():
            raise ValueError(f"sources.market: no {ticker} in {sources['market']['path']}")
        volume = pl.col("dollar_volume", "mktcap", "^adv_.*$")
        universe = table.select("timestamp", pl.col("security_id").alias("ticker"), volume)
        return {
            "universe": (universe.collect(), table_manifest),
            "market": (market, market_manifest),
        }

    def __init__(
        self,
        inputs: dict[str, pl.DataFrame],
        axis: pl.Series,
        *,
        beta_bars: int = 252,
        idio_bars: int = 63,
        amihud_bars: int = 21,
        adv_short_bars: int = 20,
        adv_long_bars: int = 63,
    ) -> None:
        if min(beta_bars, idio_bars) < 3 or amihud_bars < 1:
            raise ValueError("beta_bars and idio_bars must be >= 3, amihud_bars >= 1")
        if adv_short_bars >= adv_long_bars:
            raise ValueError("adv_short_bars must be below adv_long_bars")
        self.beta_bars, self.idio_bars, self.amihud_bars = beta_bars, idio_bars, amihud_bars
        self._adv_short, self._adv_long = f"adv_{adv_short_bars}", f"adv_{adv_long_bars}"
        super().__init__(inputs, axis)

    def lookbacks(self) -> dict[str, int | None]:
        # w returns need w + 1 closes.
        closes = max(self.beta_bars, self.idio_bars, self.amihud_bars) + 1
        return {
            "prices": closes,
            "features": 1,
            "universe": self.amihud_bars,
            "market": closes,
        }

    def build_at(self, t: datetime, inputs: dict[str, pl.DataFrame]) -> GraphSnapshot:
        feats = inputs["features"].sort("ticker")
        nodes = feats["ticker"].to_list()
        names = [c for c in feats.columns if c not in ("timestamp", "ticker")]
        own = self._columns(t, nodes, inputs)
        for j, name in enumerate(COLUMNS):
            missing = ~np.isfinite(own[:, j])
            if missing.all() and len(nodes):
                raise ValueError(f"features_only: no stock has {name} at {t}")
            own[missing, j] = np.median(own[~missing, j]) if len(nodes) else 0.0
        n, columns = len(nodes), [*names, *COLUMNS]
        return GraphSnapshot(
            timestamp=t,
            node_ids=np.array(nodes, dtype=str),
            node_type=np.zeros(n, dtype=np.int64),
            node_type_names=("equity",),
            target_mask=np.ones(n, dtype=bool),
            x=np.hstack([feats.select(names).to_numpy(), own]).astype(np.float32),
            feature_names=np.array(columns, dtype=str),
            feature_owner=np.zeros(len(columns), dtype=np.int64),
            edge_index=np.zeros((2, 0), dtype=np.int64),
            edge_weight=np.zeros(0, dtype=np.float32),
            edge_type=np.zeros(0, dtype=np.int64),
            edge_type_names=(),
            edge_attr=np.zeros((0, 0), dtype=np.float32),
            edge_attr_names=np.array([], dtype=str),
        )

    def _columns(self, t: datetime, nodes: list[str], inputs: dict[str, pl.DataFrame]):
        """[nodes, COLUMNS] raw values, NaN where a stock lacks the data."""
        closes = _matrix(inputs["prices"], "close", nodes)
        rets = _returns(closes.select(nodes).to_numpy())
        market = closes.select("timestamp").join(inputs["market"], on="timestamp", how="left")
        mkt = _returns(market.sort("timestamp")["close"].to_numpy().reshape(-1, 1))[:, 0]

        today = pl.DataFrame({"ticker": nodes}, schema={"ticker": pl.String}).join(
            inputs["universe"].filter(pl.col("timestamp") == t),
            on="ticker",
            how="left",
            maintain_order="left",
        )
        cap = _floats(today["mktcap"])
        short, long = _floats(today[self._adv_short]), _floats(today[self._adv_long])

        # |return| per dollar traded, on the same sessions.
        w = self.amihud_bars
        stamps = closes.select("timestamp").tail(w)
        traded = stamps.join(
            _matrix(inputs["universe"], "dollar_volume", nodes), on="timestamp", how="left"
        )
        dollars = traded.sort("timestamp").select(nodes).to_numpy().astype(np.float64)
        dollars[~(dollars > 0)] = np.nan

        beta, _ = market_model(rets[-self.beta_bars :], mkt[-self.beta_bars :])
        _, idio = market_model(rets[-self.idio_bars :], mkt[-self.idio_bars :])
        with np.errstate(divide="ignore", invalid="ignore"):
            impact = np.abs(rets[-w:]) / dollars[-len(rets[-w:]) :]
            seen = np.isfinite(impact)
            amihud = np.where(seen, impact, 0.0).sum(0) / seen.sum(0)
            return np.column_stack([np.log(cap), long / cap, amihud, short / long, beta, idio])


def _matrix(df: pl.DataFrame, value: str, nodes: list[str]) -> pl.DataFrame:
    """Bars x nodes table of `value` (plus `timestamp`), null where a node has no row. Every
    bar in `df` is kept, whichever tickers traded on it."""
    wide = df.filter(pl.col("ticker").is_in(nodes)).pivot(
        on="ticker", index="timestamp", values=value
    )
    bars = df.select(pl.col("timestamp").unique())
    wide = bars.join(wide, on="timestamp", how="left").sort("timestamp")
    absent = [pl.lit(None, pl.Float64).alias(n) for n in nodes if n not in wide.columns]
    return wide.with_columns(absent)


def _returns(closes: np.ndarray) -> np.ndarray:
    closes = closes.astype(np.float64)
    return closes[1:] / closes[:-1] - 1


def _floats(s: pl.Series) -> np.ndarray:
    return s.cast(pl.Float64).to_numpy().astype(np.float64)
