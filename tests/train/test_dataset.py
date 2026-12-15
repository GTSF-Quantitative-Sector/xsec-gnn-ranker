from dataclasses import replace
from datetime import timedelta

import numpy as np
import polars as pl
import pytest

from gnns.train.dataset import build_dataset, neutral_target, normalize, target_spec, to_data
from tests.data.test_snapshot import _snapshot  # AAPL, XOM (equity) + crude (commodity)

COLS = ["mom_20", "vol_20", "px_level"]


def _labels(s, rows: dict[str, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {"timestamp": [s.timestamp] * len(rows), "ticker": list(rows), "fwd_return": rows.values()}
    )


def test_rank_scales_ties_and_lone_nodes():
    v = np.array([[3.0], [1.0], [2.0], [2.0]], dtype=np.float32)
    out = normalize(v, np.zeros(4, dtype=np.int64), np.zeros(1, dtype=np.int64), "rank")
    assert out[:, 0].tolist() == pytest.approx([1, -1, 0, 0])
    lone = normalize(v[:1], np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), "rank")
    assert lone.tolist() == [[0.0]]


def test_zscore_clips_and_handles_no_spread():
    v = np.array([[0.0]] * 10 + [[100.0]], dtype=np.float32)
    out = normalize(v, np.zeros(11, dtype=np.int64), np.zeros(1, dtype=np.int64), "zscore")
    assert out.max() == pytest.approx(3.0)
    flat = normalize(
        np.ones((3, 1), dtype=np.float32),
        np.zeros(3, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        "zscore",
    )
    assert flat.tolist() == [[0.0]] * 3


def test_normalizes_within_each_node_type_and_keeps_column_blocks():
    s = _snapshot()
    d = to_data(s, None, COLS, [], "rank")
    # Equities ranked among themselves; the lone commodity gets 0; padding stays 0.
    assert d["x"].tolist() == [[-1, -1, 0], [1, 1, 0], [0, 0, 0]]


def test_prescaled_columns_pass_through_while_the_rest_are_ranked():
    # mom_20 is the same for both equities (e.g. a macro value copied onto each node):
    # ranking would erase it to 0, so the builder marks it prescaled.
    x = np.array([[0.7, 0.2, 0], [0.7, 0.4, 0], [0, 0, 78.2]], dtype=np.float32)
    s = _snapshot(x=x, feature_prescaled=np.array([True, False, False]))
    d = to_data(s, None, COLS, [], "rank")
    assert d["x"].flatten().tolist() == pytest.approx([0.7, -1, 0, 0.7, 1, 0, 0, 0, 0])
    # Column selection keeps each column's flag.
    assert to_data(s, None, ["vol_20", "mom_20"], [], "rank")["x"][:, 1].tolist() == (
        pytest.approx([0.7, 0.7, 0.0])
    )


def test_labels_and_mask_keep_every_node():
    s = _snapshot()
    d = to_data(s, _labels(s, {"AAPL": 0.02}), COLS, [], "none")
    assert d.node_ids == ["AAPL", "XOM", "crude"]  # XOM has no label but stays in the graph
    assert d["y"].tolist() == pytest.approx([0.02, 0.0, 0.0])
    assert d["label_mask"].tolist() == [True, False, False]  # crude is never ranked
    assert d["edge_index"].shape == (2, 2)


def test_neutral_target_is_uncorrelated_with_the_neutralizing_ranks():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 2))
    y = 0.8 * z[:, 0] + rng.normal(size=200)  # mostly explained by the first column
    mask = np.ones(200, dtype=bool)
    mask[:5] = False
    out = neutral_target(y, mask, z)
    assert np.isnan(out[:5]).all()
    ranks = normalize(z[mask], np.zeros(195, dtype=np.int64), np.zeros(2, dtype=np.int64), "rank")
    for j in range(2):
        assert abs(np.corrcoef(out[mask], ranks[:, j])[0, 1]) < 1e-9
    raw_rank = normalize(
        y[mask, None], np.zeros(195, dtype=np.int64), np.zeros(1, dtype=np.int64), "rank"
    )
    assert np.corrcoef(raw_rank[:, 0], ranks[:, 0])[0, 1] > 0.4  # there was something to remove
    # A column that is the same for every node explains nothing: the target is y's rank.
    flat = neutral_target(y, mask, np.ones((200, 1)))
    assert flat[mask] == pytest.approx(raw_rank[:, 0])


def test_neutral_target_by_hand():
    # Ranks of vol: -1, -0.5, 0, 0.5, 1; of y: 0.5, 1, 0, -1, -0.5; slope -0.8 (README example).
    y = np.array([0.03, 0.05, 0.01, -0.02, 0.0])
    vol = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    out = neutral_target(y, np.ones(5, dtype=bool), vol)
    assert out == pytest.approx([-0.3, 0.6, 0.0, -0.6, 0.3])


def test_to_data_trains_on_the_neutral_target_and_keeps_the_return():
    s = _snapshot()
    labels = _labels(s, {"AAPL": 0.02, "XOM": -0.01})
    raw = to_data(s, labels, COLS, [], "none")
    assert raw["y"].tolist() == raw["ret"].tolist() == pytest.approx([0.02, -0.01, 0.0])
    d = to_data(s, labels, COLS, [], "none", ["vol_20"])
    assert d["ret"].tolist() == pytest.approx([0.02, -0.01, 0.0])
    # Two ranked nodes: the volatility rank explains their order completely.
    assert d["y"].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert d["label_mask"].tolist() == raw["label_mask"].tolist()
    with pytest.raises(ValueError, match="target.neutralize columns"):
        to_data(s, labels, COLS, [], "none", ["vol_63"])


def test_target_spec_reads_and_checks_the_graph_block():
    assert target_spec({}) == []
    assert target_spec({"target": {"neutralize": ["volatility_63"]}}) == ["volatility_63"]
    with pytest.raises(ValueError, match="unknown keys"):
        target_spec({"target": {"neutralise": ["volatility_63"]}})
    with pytest.raises(ValueError, match="list of column names"):
        target_spec({"target": {"neutralize": "volatility_63"}})


def test_selects_only_listed_columns():
    s = _snapshot()
    d = to_data(s, None, ["vol_20"], ["sign"], "none")
    assert d["x"][:, 0].tolist() == pytest.approx([0.2, 0.4, 0.0])
    assert d["edge_attr"].tolist() == [[-1.0], [1.0]]
    assert to_data(s, None, ["vol_20"], [], "none")["edge_attr"].shape == (2, 0)
    with pytest.raises(ValueError, match="not in snapshot"):
        to_data(s, None, ["momentun_20"], [], "none")


def test_build_dataset_keeps_snapshots_in_the_period():
    a = _snapshot()
    b = replace(a, timestamp=a.timestamp + timedelta(days=7))
    cfg = {
        "graph": {
            "features": {"list": [{"name": "mom", "bars": 20}]},
            "extra_model_features": ["vol_20"],
        },
        "normalize": "rank",
    }
    data = build_dataset([a, b], _labels(b, {"XOM": 0.01}), b.timestamp, b.timestamp, cfg)
    assert len(data) == 1 and data[0].timestamp == b.timestamp
    assert data[0]["x"].shape == (3, 2)
    assert data[0]["label_mask"].tolist() == [False, True, False]


def test_bad_normalize_raises():
    with pytest.raises(ValueError, match="normalize must be"):
        to_data(_snapshot(), None, COLS, [], "minmax")
