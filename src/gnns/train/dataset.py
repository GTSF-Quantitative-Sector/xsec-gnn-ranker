"""GraphSnapshotDataset: snapshots + labels for one period -> PyG `Data` samples.

One sample is one snapshot (the whole cross-section at t). Which columns reach the model:
docs/CONTRACTS.md, "What reaches the model". Decisions: src/gnns/train/CLAUDE.md.
"""

from datetime import datetime

import numpy as np
import polars as pl
import torch
from torch_geometric.data import Data

from gnns.data.features import column_names
from gnns.data.snapshot import GraphSnapshot


def model_columns(graph: dict) -> tuple[list[str], list[str]]:
    """(node columns, edge columns) the model receives, from a construction's graph config."""
    nodes = column_names(graph["features"]["list"]) + graph.get("extra_model_features", [])
    return nodes, graph.get("model_edge_attrs", [])


def build_dataset(
    snapshots: list[GraphSnapshot],
    labels: pl.DataFrame,
    start: datetime,
    end: datetime,
    cfg: dict,
) -> list[Data]:
    """One `Data` per snapshot with start <= timestamp <= end (inclusive, e.g. a fold period)."""
    node_cols, edge_cols = model_columns(cfg["graph"])
    neutralize = target_spec(cfg["graph"])
    by_t = labels.partition_by("timestamp", as_dict=True)
    return [
        to_data(s, by_t.get((s.timestamp,)), node_cols, edge_cols, cfg["normalize"], neutralize)
        for s in snapshots
        if start <= s.timestamp <= end
    ]


def target_spec(graph: dict) -> list[str]:
    """The snapshot columns the training target is neutralized against (graph `target:`
    block, `neutralize: [...]`); [] = train on the raw forward return."""
    spec = graph.get("target") or {}
    if unknown := sorted(spec.keys() - {"neutralize"}):
        raise ValueError(f"graph target: unknown keys {unknown}; valid: ['neutralize']")
    cols = spec.get("neutralize") or []
    if not isinstance(cols, list) or not all(isinstance(c, str) for c in cols):
        raise ValueError(f"graph target.neutralize must be a list of column names, got {cols!r}")
    return cols


def neutral_target(y: np.ndarray, mask: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Rank of `y` among the `mask` nodes, minus its least-squares fit on the ranks of the
    columns of `z` (all scaled to [-1, 1], with an intercept): what those columns don't
    explain at this date. NaN outside `mask`. Uses this date's labels only."""
    out = np.full(len(y), np.nan, dtype=np.float64)
    if mask.sum() < 2:
        out[mask] = 0.0
        return out
    if not np.isfinite(z[mask]).all():
        raise ValueError("target.neutralize: a ranked node has no value in a neutralizing column")
    r = _rank(y[mask].astype(np.float64))
    design = np.column_stack([np.ones(mask.sum()), *(_rank(c) for c in z[mask].T.astype(float))])
    coef = np.linalg.lstsq(design, r, rcond=None)[0]
    out[mask] = r - design @ coef
    return out


def to_data(
    s: GraphSnapshot,
    labels_t: pl.DataFrame | None,
    node_cols: list[str],
    edge_cols: list[str],
    how: str,
    neutralize: list[str] | None = None,
) -> Data:
    """Select model columns, normalize them, and attach labels; nodes are never dropped.

    `y` is the training target: the forward return, or with `neutralize` its rank net of
    those snapshot columns (`neutral_target`). `ret` is always the forward return."""
    cols = _indices(s.feature_names, node_cols, "node")
    x = normalize(s.x[:, cols], s.node_type, s.feature_owner[cols], how, s.feature_prescaled[cols])
    edge_attr = s.edge_attr[:, _indices(s.edge_attr_names, edge_cols, "edge")]

    fwd = (
        {}
        if labels_t is None
        else dict(zip(labels_t["ticker"], labels_t["fwd_return"], strict=True))
    )
    y = np.array([fwd.get(n, np.nan) for n in s.node_ids], dtype=np.float32)
    # Ranked nodes with a label count in the loss and IC; the rest still pass messages.
    label_mask = s.target_mask & np.isfinite(y)
    target = y
    if neutralize:
        z = s.x[:, _indices(s.feature_names, neutralize, "target.neutralize")]
        target = neutral_target(y, label_mask, z).astype(np.float32)
    return Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(s.edge_index),
        edge_weight=torch.from_numpy(s.edge_weight),
        edge_attr=torch.from_numpy(np.ascontiguousarray(edge_attr)),
        y=torch.from_numpy(np.nan_to_num(target)),
        ret=torch.from_numpy(np.nan_to_num(y)),
        label_mask=torch.from_numpy(label_mask),
        target_mask=torch.from_numpy(s.target_mask),
        node_type=torch.from_numpy(s.node_type),
        node_ids=s.node_ids.tolist(),
        timestamp=s.timestamp,
        # Whether t's label window is complete (any node has a label): only then are
        # unlabeled target nodes kept in predictions, with a null fwd_return (#3).
        labeled=labels_t is not None,
    )


def normalize(
    x: np.ndarray,
    node_type: np.ndarray,
    owner: np.ndarray,
    how: str,
    prescaled: np.ndarray | None = None,
) -> np.ndarray:
    """Scale each column across the nodes of the type that owns it, at one t.
    Columns marked `prescaled` (the builder already scaled them) pass through unchanged."""
    if how not in _SCALERS:
        raise ValueError(f"normalize must be one of {sorted(_SCALERS)}, got {how!r}")
    scale = ~prescaled if prescaled is not None else np.ones(len(owner), dtype=bool)
    out = x.copy()
    for t in np.unique(owner):
        block = np.ix_(node_type == t, (owner == t) & scale)
        if out[block].size:
            out[block] = np.apply_along_axis(_SCALERS[how], 0, x[block])
    return out


def _rank(v: np.ndarray) -> np.ndarray:
    """Percentile rank scaled to [-1, 1]; ties share their average rank; a lone node gets 0."""
    if len(v) < 2:
        return np.zeros_like(v)
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(1, len(v) + 1)
    _, group = np.unique(v, return_inverse=True)
    r = (np.bincount(group, r) / np.bincount(group))[group]
    return 2 * (r - 1) / (len(v) - 1) - 1


def _zscore(v: np.ndarray) -> np.ndarray:
    """(v - mean) / std clipped to ±3; 0 when there is no spread."""
    sd = v.std()
    return np.zeros_like(v) if sd == 0 else np.clip((v - v.mean()) / sd, -3, 3)


_SCALERS = {"rank": _rank, "zscore": _zscore, "none": lambda v: v}


def _indices(names: np.ndarray, wanted: list[str], kind: str) -> np.ndarray:
    pos = {n: i for i, n in enumerate(names)}
    if missing := [w for w in wanted if w not in pos]:
        raise ValueError(f"{kind} columns {missing} not in snapshot; available: {list(names)}")
    return np.array([pos[w] for w in wanted], dtype=np.int64)
