from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from gnns.data import features
from gnns.data.snapshot import GraphSnapshot
from gnns.graphs.glasso import ResidualGlassoBuilder
from gnns.graphs.leadlag import CHANNELS, LeadLagBuilder, sequence_columns
from gnns.graphs.stats import glasso_partial_corr, lead_lag_signal

FEATURES_CFG = {"min_history_bars": 30, "list": [{"name": "momentum", "bars": 5}]}
TICKERS = ("AAA", "BBB", "CCC", "DDD", "EEE")
COLS = ["timestamp", "ticker", "open", "high", "low", "close", "volume"]


def _prices(n_bars: int = 80) -> pl.DataFrame:
    """Daily bars: a market factor in every name, plus a factor AAA and BBB share."""
    rng = np.random.default_rng(5)
    t0 = datetime(2024, 1, 1, 16, tzinfo=ZoneInfo("America/New_York"))
    market, pair = rng.normal(0, 0.01, n_bars), rng.normal(0, 0.01, n_bars)
    rows = []
    for k in TICKERS:
        rets = market + rng.normal(0, 0.005, n_bars) + (pair if k in ("AAA", "BBB") else 0)
        close = 100 * np.cumprod(1 + rets)
        open_ = close * (1 + rng.normal(0, 0.004, n_bars))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n_bars))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n_bars))
        volume = rng.uniform(1e6, 3e6, n_bars)
        bars = np.stack([open_, high, low, close, volume], axis=1).tolist()
        rows += [(t0 + timedelta(days=i), k, *bars[i]) for i in range(n_bars)]
    return pl.DataFrame(rows, schema=COLS, orient="row")


def _builder(prices: pl.DataFrame, cls: type = LeadLagBuilder, **params):
    inputs = {"prices": prices, "features": features.compute(prices, FEATURES_CFG)}
    base = {"window_bars": 30, "alpha": 0.05}
    if cls is LeadLagBuilder:
        base |= {"top_n": 2, "seq_bars": 4}
    return cls(inputs, prices["timestamp"].unique(), **(base | params))


def _panel(prices: pl.DataFrame, column: str) -> np.ndarray:
    """[bars, TICKERS] of one column, oldest first."""
    wide = prices.pivot(on="ticker", index="timestamp", values=column).sort("timestamp")
    return wide.select(TICKERS).to_numpy()


def _pairs(s: GraphSnapshot) -> set[tuple[int, int]]:
    return set(zip(*s.edge_index.tolist(), strict=True))


def test_candidates_are_each_nodes_strongest_partial_correlations():
    prices = _prices()
    s = _builder(prices).build(prices["timestamp"].sort()[-1])
    closes = _panel(prices, "close")[-31:]
    est = glasso_partial_corr(closes[1:] / closes[:-1] - 1, 0.05, 0.9)

    src, dst = s.edge_index
    for i in range(len(TICKERS)):
        row = np.abs(est.pcorr[i])
        nonzero = np.flatnonzero(row)
        assert set(src[dst == i].tolist()) == set(nonzero[np.argsort(-row[nonzero])][:2].tolist())
    assert 0 < s.edge_index.shape[1] <= 2 * len(TICKERS)
    assert s.edge_type_names == ("candidate_leader",)
    assert s.edge_attr_names.tolist() == ["pcorr", "corr"]
    assert s.edge_attr[:, 0] == pytest.approx(est.pcorr[src, dst], abs=1e-6)
    assert s.edge_attr[:, 1] == pytest.approx(est.corr[src, dst], abs=1e-6)
    assert s.edge_weight == pytest.approx(np.abs(s.edge_attr[:, 0]))


def test_with_room_for_every_neighbor_the_candidates_are_phase_1s_edges():
    # seq_bars longer than window_bars: graphical lasso must still see only its own window.
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    lead = _builder(prices, top_n=10, seq_bars=40).build(t)
    phase1 = _builder(prices, cls=ResidualGlassoBuilder).build(t)
    assert _pairs(lead) == _pairs(phase1)


def test_sequence_columns_hold_each_nodes_last_bars_newest_first():
    prices = _prices()
    s = _builder(prices).build(prices["timestamp"].sort()[-1])
    names = s.feature_names.tolist()
    assert names == ["momentum_5", *sequence_columns(CHANNELS, 4)]
    col = {n: s.x[:, j] for j, n in enumerate(names)}
    close, open_, high, low = (_panel(prices, c) for c in ("close", "open", "high", "low"))
    for k in range(4):
        r = -1 - k
        assert col[f"ret_{k}"] == pytest.approx(close[r] / close[r - 1] - 1, rel=1e-5)
        assert col[f"open_{k}"] == pytest.approx(open_[r] / close[r] - 1, rel=1e-5)
        assert col[f"high_{k}"] == pytest.approx(high[r] / close[r] - 1, rel=1e-5)
        assert col[f"low_{k}"] == pytest.approx(low[r] / close[r] - 1, rel=1e-5)
    logv = np.log1p(_panel(prices, "volume")[-4:])
    for k in range(4):
        assert col[f"volume_{k}"] == pytest.approx(logv[-1 - k] - logv.mean(axis=0), abs=1e-5)


def test_a_missing_bar_gets_that_bars_median_across_nodes():
    prices = _prices()
    axis = prices["timestamp"].unique().sort()
    gapped = prices.filter(~((pl.col("ticker") == "EEE") & (pl.col("timestamp") == axis[-2])))
    s, full = _builder(gapped).build(axis[-1]), _builder(prices).build(axis[-1])
    names, e = s.feature_names.tolist(), s.node_ids.tolist().index("EEE")
    others = [i for i in range(len(TICKERS)) if i != e]
    # ret_0 needs the missing close too; the other channels only the missing bar.
    for name in ("ret_0", "ret_1", "open_1", "high_1", "low_1", "volume_1"):
        j = names.index(name)
        assert s.x[e, j] == pytest.approx(np.median(s.x[others, j]), rel=1e-5)
    for name in ("open_0", "ret_2", "low_3"):
        j = names.index(name)
        assert s.x[e, j] == pytest.approx(full.x[e, j])


def test_no_lookahead_truncating_the_future_changes_nothing():
    prices = _prices()
    t = prices["timestamp"].unique().sort()[50]
    full = _builder(prices).build(t)
    truncated = _builder(prices.filter(pl.col("timestamp") <= t)).build(t)
    for name in ("node_ids", "x", "feature_names", "edge_index", "edge_weight", "edge_attr"):
        assert np.array_equal(getattr(full, name), getattr(truncated, name))


def test_lead_lag_signal_columns_come_before_the_sequence():
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    s = _builder(prices, lead_lag_signal=3).build(t)
    names = s.feature_names.tolist()
    assert names == ["momentum_5", "ll_signal", "ll_lag", *sequence_columns(CHANNELS, 4)]
    closes = _panel(prices, "close")[-31:]
    src, dst = s.edge_index
    signal, lag = lead_lag_signal(closes[1:] / closes[:-1] - 1, src, dst, 3)
    linked = np.isfinite(signal)
    assert linked.any()
    assert s.x[linked, 1] == pytest.approx(signal[linked], rel=1e-5, abs=1e-7)
    assert s.x[linked, 2] == pytest.approx(lag[linked], rel=1e-5)
    plain = _builder(prices).build(t)
    assert np.array_equal(np.delete(s.x, [1, 2], axis=1), plain.x)  # nothing else changes
    truncated = _builder(prices.filter(pl.col("timestamp") <= t), lead_lag_signal=3).build(t)
    assert np.array_equal(truncated.x, s.x)


@pytest.mark.parametrize(
    "params",
    [
        {"top_n": 0},
        {"seq_bars": 0},
        {"channels": ["ret", "vwap"]},
        {"channels": []},
        {"channels": ["ret", "ret"]},
        {"market": "SPY"},
        {"alpha": 0},
        {"lead_lag_signal": 30},
    ],
)
def test_bad_params_raise(params):
    with pytest.raises(ValueError):
        _builder(_prices(), **params)


def _graph_cfg(**graph) -> dict:
    params = {"window_bars": 30, "alpha": 0.05, "top_n": 2}
    base = {
        "params": params | {"seq_bars": 3, "channels": ["ret", "volume"]},
        "extra_model_features": sequence_columns(["ret", "volume"], 3),
        "model": {"name": "leadlag", "seq_bars": 3, "channels": 2},
        "baseline": {"name": "lstm", "seq_bars": 3, "channels": 2},
    }
    return {"graph": base | graph}


def test_check_config_accepts_matching_sequence_settings():
    LeadLagBuilder.check_config(_graph_cfg())
    # Models without a sequence may leave the sequence columns out.
    no_seq = {"model": {"name": "gatv2"}, "baseline": {"name": "mlp"}}
    LeadLagBuilder.check_config(_graph_cfg(extra_model_features=[], **no_seq))
    # The signal columns may come before the sequence ones.
    cfg = _graph_cfg(extra_model_features=["ll_signal", *sequence_columns(["ret", "volume"], 3)])
    cfg["graph"]["params"]["lead_lag_signal"] = 3
    LeadLagBuilder.check_config(cfg)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            {"extra_model_features": ["ret_0", "ret_1", "ret_2"]},
            r"in this order: \[ret_0, ret_1, ret_2, volume_0, volume_1, volume_2\]",
        ),
        ({"extra_model_features": []}, "must end with the sequence columns"),
        (
            {"extra_model_features": ["corr_x", *sequence_columns(["ret", "volume"], 3)]},
            r"before them only \['ll_signal', 'll_lag'\]",
        ),
        (
            {"extra_model_features": ["ll_signal", *sequence_columns(["ret", "volume"], 3)]},
            "need params.lead_lag_signal",
        ),
        (
            {"model": {"name": "leadlag", "seq_bars": 5, "channels": 2}},
            "model needs seq_bars: 3 and channels: 2",
        ),
        ({"baseline": {"name": "lstm", "seq_bars": 3}}, "baseline needs seq_bars: 3"),
    ],
)
def test_check_config_rejects_mismatched_sequence_settings(change, match):
    with pytest.raises(ValueError, match=match):
        LeadLagBuilder.check_config(_graph_cfg(**change))


def test_random_candidates_keep_each_followers_count_and_edge_columns():
    prices = _prices()
    t = prices["timestamp"].unique().sort()[60]
    real = _builder(prices).build(t)
    rand = _builder(prices, random_candidates=True).build(t)
    assert np.array_equal(real.edge_index[1], rand.edge_index[1])  # same followers, in order
    assert (rand.edge_index[0] != rand.edge_index[1]).all()
    for f in np.unique(rand.edge_index[1]):
        leaders = rand.edge_index[0][rand.edge_index[1] == f]
        assert len(set(leaders.tolist())) == len(leaders)
    assert np.array_equal(real.edge_attr, rand.edge_attr)
    truncated = _builder(prices.filter(pl.col("timestamp") <= t), random_candidates=True)
    assert np.array_equal(rand.edge_index, truncated.build(t).edge_index)
