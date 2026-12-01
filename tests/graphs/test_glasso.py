from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from gnns.data import features
from gnns.graphs import cache
from gnns.graphs.glasso import ResidualGlassoBuilder
from gnns.graphs.stats import (
    centrality,
    glasso_partial_corr,
    leave_one_out_mean,
    neighbor_momentum,
    residualize,
)

FEATURES_CFG = {"min_history_bars": 30, "list": [{"name": "momentum", "bars": 5}]}
TICKERS = ("AAA", "BBB", "CCC", "DDD", "EEE")


def _prices(n_bars: int = 80) -> pl.DataFrame:
    """A market factor in every name, plus a shared factor in AAA and BBB only."""
    rng = np.random.default_rng(3)
    t0 = datetime(2024, 1, 1, 16, tzinfo=ZoneInfo("America/New_York"))
    market, pair = rng.normal(0, 0.01, n_bars), rng.normal(0, 0.01, n_bars)
    rows = []
    for k in TICKERS:
        rets = market + rng.normal(0, 0.005, n_bars) + (pair if k in ("AAA", "BBB") else 0)
        closes = 100 * np.cumprod(1 + rets)
        rows += [(t0 + timedelta(days=i), k, float(closes[i])) for i in range(n_bars)]
    return pl.DataFrame(rows, schema=["timestamp", "ticker", "close"], orient="row")


def _builder(prices: pl.DataFrame, **params) -> ResidualGlassoBuilder:
    inputs = {"prices": prices, "features": features.compute(prices, FEATURES_CFG)}
    params = {"window_bars": 30, "alpha": 0.05} | params
    return ResidualGlassoBuilder(inputs, prices["timestamp"].unique(), **params)


def test_edges_are_nonzero_partial_correlations_both_ways():
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    s = _builder(prices, market="universe_mean").build(t)

    wide = prices.pivot(on="ticker", index="timestamp", values="close").sort("timestamp")
    closes = wide.select(TICKERS).to_numpy()[-31:]
    rets = closes[1:] / closes[:-1] - 1
    est = glasso_partial_corr(residualize(rets, leave_one_out_mean(rets)), 0.05, 0.9)

    assert s.node_ids.tolist() == list(TICKERS)
    assert s.edge_attr_names.tolist() == ["pcorr", "corr"]
    assert s.edge_index.shape[1] == 2 * (est.pcorr != 0).sum() // 2
    src, dst = s.edge_index
    assert s.edge_attr[:, 0] == pytest.approx(est.pcorr[src, dst], abs=1e-6)
    assert s.edge_attr[:, 1] == pytest.approx(est.corr[src, dst], abs=1e-6)
    assert s.edge_weight == pytest.approx(np.abs(s.edge_attr[:, 0]))
    e = s.edge_index.shape[1] // 2
    assert np.array_equal(s.edge_index[:, :e], s.edge_index[::-1, e:])


def test_the_planted_pair_is_the_strongest_edge():
    # market: none. A leave-one-out mean of 4 names would carry half the pair's shared
    # factor into the others' residuals and hide the edge.
    prices = _prices()
    s = _builder(prices, market="none").build(prices["timestamp"].sort()[-1])
    top = s.edge_index[:, np.argmax(s.edge_weight)]
    assert sorted(s.node_ids[top].tolist()) == ["AAA", "BBB"]


def test_market_none_is_the_default_and_uses_raw_returns():
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    s = _builder(prices).build(t)
    wide = prices.pivot(on="ticker", index="timestamp", values="close").sort("timestamp")
    closes = wide.select(TICKERS).to_numpy()[-31:]
    est = glasso_partial_corr(closes[1:] / closes[:-1] - 1, 0.05, 0.9)
    assert s.edge_attr[:, 0] == pytest.approx(est.pcorr[s.edge_index[0], s.edge_index[1]])


def test_node_with_too_few_returns_is_scored_without_edges():
    prices = _prices()
    axis = prices["timestamp"].unique().sort()
    gaps = axis[-20:-15]  # 5 missing closes -> 6 missing returns of the last 30
    prices = prices.filter(
        ~((pl.col("ticker") == "EEE") & pl.col("timestamp").is_in(gaps.to_list()))
    )
    s = _builder(prices).build(axis[-1])
    e = int(np.flatnonzero(s.node_ids == "EEE")[0])
    assert s.target_mask[e]
    assert not (s.edge_index == e).any()
    assert (s.edge_index.shape[1]) > 0  # the other nodes still link


def test_no_lookahead_truncating_the_future_changes_nothing():
    prices = _prices()
    t = prices["timestamp"].sort().unique()[50]
    full = _builder(prices).build(t)
    truncated = _builder(prices.filter(pl.col("timestamp") <= t)).build(t)
    for name in ("node_ids", "x", "edge_index", "edge_weight", "edge_attr"):
        assert np.array_equal(getattr(full, name), getattr(truncated, name))


def test_neighbor_momentum_columns_follow_the_static_features():
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    s = _builder(prices, neighbor_momentum=[5, 20]).build(t)
    assert s.feature_names.tolist() == ["momentum_5", "nbr_mom_5", "nbr_mom_20"]
    wide = prices.pivot(on="ticker", index="timestamp", values="close").sort("timestamp")
    closes = wide.select(TICKERS).to_numpy()[-31:]
    est = glasso_partial_corr(closes[1:] / closes[:-1] - 1, 0.05, 0.9)
    for col, k in ((1, 5), (2, 20)):
        expected = neighbor_momentum(est.pcorr, closes, k)
        linked = np.isfinite(expected)
        assert linked.any()
        assert s.x[linked, col] == pytest.approx(expected[linked], rel=1e-5)
        assert (s.x[~linked, col] == np.median(expected[linked]).astype(np.float32)).all()
    assert np.array_equal(_builder(prices).build(t).x, s.x[:, :1])  # default: no columns


def test_signed_edges_split_the_edges_by_sign():
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    kinds = set()
    # Here market none gives only positive partial correlations, universe_mean only negative.
    for market in ("none", "universe_mean"):
        plain = _builder(prices, market=market).build(t)
        signed = _builder(prices, market=market, signed_edges=True).build(t)
        assert plain.edge_type_names == ("partial_corr",) and not plain.edge_type.any()
        assert signed.edge_type_names == ("positive", "negative")
        assert np.array_equal(signed.edge_type, (signed.edge_attr[:, 0] < 0).astype(np.int64))
        for name in ("edge_index", "edge_weight", "edge_attr", "x"):
            assert np.array_equal(getattr(plain, name), getattr(signed, name))
        kinds |= set(signed.edge_type.tolist())
    assert kinds == {0, 1}


def _edges(s) -> set[tuple[int, int]]:
    return set(zip(*s.edge_index.tolist(), strict=True))


def test_persistence_keeps_the_edges_present_in_enough_windows():
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    wide = prices.pivot(on="ticker", index="timestamp", values="close").sort("timestamp")
    closes = wide.select(TICKERS).to_numpy()
    nonzero = []
    for back in (0, 5, 10):  # the current window and the two before it, 5 bars apart
        window = closes[len(closes) - back - 31 : len(closes) - back]
        est = glasso_partial_corr(window[1:] / window[:-1] - 1, 0.05, 0.9)
        nonzero.append(est.pcorr != 0)
    in_all = set(zip(*np.nonzero(nonzero[0] & nonzero[1] & nonzero[2]), strict=True))

    strict = _builder(prices, persist_windows=3, persist_min=3).build(t)
    assert _edges(strict) == in_all
    assert _edges(strict) <= _edges(_builder(prices).build(t))
    # Needing 1 of 3 keeps exactly today's edges: an edge must exist today to have a value.
    assert _edges(_builder(prices, persist_windows=3, persist_min=1).build(t)) == _edges(
        _builder(prices).build(t)
    )
    assert _builder(prices, persist_windows=3).lookbacks()["prices"] == 31 + 10


def test_persistence_reuses_earlier_snapshots_solves_after_a_node_joins(monkeypatch):
    """Earlier windows are estimated on their own date's nodes, as those snapshots were, so a
    node that joined since doesn't make them new solves (S&P 500 membership changes)."""
    prices = _prices()
    ts = prices["timestamp"].unique().sort()
    # EEE's first bar is bar 15, so it becomes eligible (30 bars of history) at bar 45.
    prices = prices.filter((pl.col("ticker") != "EEE") | (pl.col("timestamp") >= ts[15]))
    solves = []
    real = cache.glasso_precision
    monkeypatch.setattr(cache, "glasso_precision", lambda *a: solves.append(a) or real(*a))
    b = _builder(prices, persist_windows=3, persist_min=3)
    assert "EEE" not in b.build(ts[42]).node_ids  # snapshots 5 bars apart, as the windows
    for i in (47, 52):
        before = len(solves)
        b.build(ts[i])
        # Only that date's own window is new; the two before it are earlier snapshots'
        # solves, the one at bar 42 made without EEE.
        assert len(solves) - before == 1
    # At bar 47 EEE was a node in neither earlier window, so its pairs are judged on today
    # alone: it keeps today's edges instead of losing them all.
    s, plain = b.build(ts[47]), _builder(prices).build(ts[47])
    eee = int(np.flatnonzero(s.node_ids == "EEE")[0])
    assert {e for e in _edges(plain) if eee in e} == {e for e in _edges(s) if eee in e} != set()


def test_persistence_sees_no_future():
    prices = _prices()
    t = prices["timestamp"].unique().sort()[60]
    params = {"persist_windows": 3, "persist_min": 2}
    full = _builder(prices, **params).build(t)
    truncated = _builder(prices.filter(pl.col("timestamp") <= t), **params).build(t)
    assert np.array_equal(full.edge_index, truncated.edge_index)
    assert np.array_equal(full.edge_attr, truncated.edge_attr)


def test_centrality_columns_describe_the_kept_edges():
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    s = _builder(prices, centrality=["degree", "eigenvector"]).build(t)
    assert s.feature_names.tolist() == ["momentum_5", "cent_degree", "cent_eigenvector"]
    n = len(s.node_ids)
    pcorr = np.zeros((n, n))
    pcorr[s.edge_index[0], s.edge_index[1]] = s.edge_attr[:, 0]
    assert s.x[:, 1] == pytest.approx(centrality(pcorr, "degree"), rel=1e-5)
    assert s.x[:, 2] == pytest.approx(centrality(pcorr, "eigenvector"), rel=1e-4, abs=1e-6)


def test_centrality_sees_no_future():
    prices = _prices()
    t = prices["timestamp"].unique().sort()[50]
    kinds = {"centrality": ["degree", "strength", "eigenvector"]}
    full = _builder(prices, **kinds).build(t)
    truncated = _builder(prices.filter(pl.col("timestamp") <= t), **kinds).build(t)
    assert np.array_equal(full.x, truncated.x)


def test_peer_deviation_is_own_return_minus_the_neighbors():
    prices = _prices()
    t = prices["timestamp"].sort()[-1]
    s = _builder(prices, neighbor_momentum=[5], peer_deviation=[1, 5]).build(t)
    assert s.feature_names.tolist() == ["momentum_5", "nbr_mom_5", "peer_dev_1", "peer_dev_5"]
    wide = prices.pivot(on="ticker", index="timestamp", values="close").sort("timestamp")
    closes = wide.select(TICKERS).to_numpy()[-31:]
    est = glasso_partial_corr(closes[1:] / closes[:-1] - 1, 0.05, 0.9)
    for col, k in ((2, 1), (3, 5)):
        expected = closes[-1] / closes[-1 - k] - 1 - neighbor_momentum(est.pcorr, closes, k)
        linked = np.isfinite(expected)
        assert linked.any()
        assert s.x[linked, col] == pytest.approx(expected[linked], rel=1e-4, abs=1e-7)
    # For linked nodes the 5-bar one is the static momentum_5 minus nbr_mom_5.
    linked = np.isfinite(neighbor_momentum(est.pcorr, closes, 5))
    assert s.x[linked, 3] == pytest.approx(s.x[linked, 0] - s.x[linked, 1], abs=1e-6)
    truncated = _builder(
        prices.filter(pl.col("timestamp") <= t), neighbor_momentum=[5], peer_deviation=[1, 5]
    ).build(t)
    assert np.array_equal(s.x, truncated.x)


def test_neighbor_momentum_sees_no_future():
    prices = _prices()
    t = prices["timestamp"].unique().sort()[50]
    full = _builder(prices, neighbor_momentum=[10]).build(t)
    truncated = _builder(prices.filter(pl.col("timestamp") <= t), neighbor_momentum=[10]).build(t)
    assert np.array_equal(full.x, truncated.x)


@pytest.mark.parametrize(
    "params",
    [
        {"market": "SPY"},
        {"alpha": 0},
        {"min_coverage": 1.5},
        {"window_bars": 2},
        {"neighbor_momentum": [0]},
        {"neighbor_momentum": [31]},
        {"neighbor_momentum": [5, 5]},
        {"peer_deviation": [0]},
        {"peer_deviation": [31]},
        {"peer_deviation": [1, 1]},
        {"persist_windows": 2, "persist_min": 0},
        {"persist_windows": 2, "persist_min": 3},
        {"persist_windows": 2, "persist_step": 0},
        {"centrality": ["closeness"]},
        {"centrality": ["degree", "degree"]},
    ],
)
def test_bad_params_raise(params):
    with pytest.raises(ValueError):
        _builder(_prices(), **params)


def test_random_edges_keep_degrees_and_values_and_see_no_future():
    prices = _prices()
    t = prices["timestamp"].unique().sort()[60]
    real = _builder(prices, centrality=["degree"]).build(t)
    rand = _builder(prices, centrality=["degree"], random_edges=True).build(t)
    n = len(real.node_ids)
    assert np.array_equal(
        np.bincount(rand.edge_index[0], minlength=n), np.bincount(real.edge_index[0], minlength=n)
    )
    assert sorted(rand.edge_attr[:, 0].tolist()) == sorted(real.edge_attr[:, 0].tolist())
    assert np.array_equal(rand.x, real.x)  # degree is the one column it can't change
    truncated = _builder(
        prices.filter(pl.col("timestamp") <= t), centrality=["degree"], random_edges=True
    ).build(t)
    assert np.array_equal(rand.edge_index, truncated.edge_index)
