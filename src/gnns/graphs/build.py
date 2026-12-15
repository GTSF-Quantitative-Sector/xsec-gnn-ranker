"""Build the configured graph's snapshots in memory: load -> features -> build each t."""

import logging
from datetime import date
from typing import NamedTuple

import polars as pl

from gnns.config import ROOT
from gnns.data import features, restrict, store, universe
from gnns.data.snapshot import GraphSnapshot
from gnns.graphs.base import GraphBuilder
from gnns.graphs.features_only import FeaturesOnlyBuilder
from gnns.graphs.macro import MacroGraphBuilder
from gnns.graphs.sector_etf import SectorETFCorrelationBuilder

log = logging.getLogger(__name__)
BUILDERS: dict[str, type[GraphBuilder]] = {
    "sector_etf_correlation": SectorETFCorrelationBuilder,
    "macro_sensitivity": MacroGraphBuilder,
    "features_only": FeaturesOnlyBuilder,
}


class Snapshots(NamedTuple):
    snapshots: list[GraphSnapshot]
    manifests: dict[str, dict]  # each dataset opened (`prices`, sources), as read then
    prices: pl.DataFrame  # the universe's prices the snapshots were built from


def build_snapshots(cfg: dict) -> Snapshots:
    """One snapshot every `horizon_bars` bars where any node is eligible and the builder
    returns at least one target node, plus the manifest of every dataset opened (`prices`
    and each of the builder's sources), as read at open time, and the prices (for labels).

    Dates whose snapshot has no target node are dropped and logged; raises if none remain.
    """
    graph = cfg["graph"]
    if graph["builder"] not in BUILDERS:
        raise ValueError(f"unknown builder {graph['builder']!r}; valid: {sorted(BUILDERS)}")
    cls = BUILDERS[graph["builder"]]
    cls.check_config(cfg)  # before any I/O
    filters = graph.get("universe_filters") or []
    restrict.check(filters)

    root = ROOT / cfg["data_root"]
    lf, price_manifest = store.open(root / graph["universe"] / cfg["data"]["bar"])
    prices = lf.collect()
    feats = features.compute(prices, graph["features"])
    axis = prices["timestamp"].unique().sort()
    if universe.exists(root, graph["universe"]):
        # Membership universe: a node must also be in the (filtered) universe table at t
        # (history still counts every bar, including those from before it joined).
        members = universe.mask(root, graph["universe"], filters)
        feats = feats.join(members, on=["timestamp", "ticker"], how="semi")
    elif filters:
        raise ValueError(
            f"graph universe_filters need a membership universe; {graph['universe']!r} has no "
            "universe table (run gnns build-universe, or remove universe_filters)"
        )
    sources = cls.load_sources(root, graph.get("sources", {}))
    if clash := sorted(sources.keys() & {"prices", "features"}):
        raise ValueError(f"{graph['builder']}: source names {clash} are reserved")
    inputs = {"prices": prices, "features": feats} | {k: df for k, (df, _) in sources.items()}
    manifests = {"prices": price_manifest} | {k: m for k, (_, m) in sources.items()}
    builder = cls(inputs, axis, **graph.get("params", {}))
    # A node's own history must cover the builder's price window, or newly eligible nodes
    # get edges from partial windows.
    min_history, need = graph["features"]["min_history_bars"], builder.lookbacks().get("prices")
    if need is not None and min_history < need - 1:
        raise ValueError(
            f"graph features.min_history_bars={min_history} is shorter than {graph['builder']}'s "
            f"price window ({need - 1} returns); newly eligible nodes would get partial windows"
        )

    eligible = set(feats["timestamp"])
    grid = _snapshot_grid(axis, cfg["data"].get("start"), min_history)
    built = [builder.build(t) for t in grid.gather_every(cfg["horizon_bars"]) if t in eligible]
    snapshots = [s for s in built if s.target_mask.any()]
    if dropped := [s.timestamp for s in built if not s.target_mask.any()]:
        log.info(
            "%s: dropped %d of %d dates with no target node (%s .. %s)",
            graph["builder"],
            len(dropped),
            len(built),
            dropped[0],
            dropped[-1],
        )
    if not snapshots:
        raise ValueError(
            f"{graph['builder']}: no snapshot has a target node; check its input coverage "
            "and history"
        )
    return Snapshots(snapshots, manifests, prices)


def _snapshot_grid(axis: pl.Series, start: date | None, min_history: int) -> pl.Series:
    """The bars snapshots may fall on: from the first bar on or after `data.start`, so the
    `horizon_bars` grid is counted from there and the bars before it are warm-up only.
    Raises if fewer than `min_history` bars precede it (the data was built for a shorter
    warm-up). Without a `start` (old configs, tests), every bar."""
    if start is None:
        return axis
    before = axis.filter(axis.dt.date() < start)
    if before.len() < min_history:
        raise ValueError(
            f"graph features.min_history_bars={min_history} needs that many bars before "
            f"data.start {start}; the built data has {before.len()}. Rebuild with gnns "
            "build-universe / gnns build-data: they start a warm-up before data.start as long "
            "as the longest min_history_bars across config/graphs/*.yaml"
        )
    grid = axis.filter(axis.dt.date() >= start)
    if grid.is_empty():
        raise ValueError(f"data.start {start} is after the last bar {axis[-1]}")
    return grid
