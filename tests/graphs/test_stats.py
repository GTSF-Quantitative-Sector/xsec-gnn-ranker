import numpy as np
import pytest
from sklearn.covariance import graphical_lasso

from gnns.graphs import stats
from gnns.graphs.stats import (
    centrality,
    glasso_admm,
    glasso_partial_corr,
    lead_lag_signal,
    leave_one_out_mean,
    neighbor_momentum,
    pairwise_corr,
    residualize,
    rewire_edges,
)


def test_matches_pairwise_corrcoef_with_gaps():
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.01, (60, 8))
    rets[:, 1] += rets[:, 0]  # some real correlation
    rets[rng.random(rets.shape) < 0.15] = np.nan

    corr, n = pairwise_corr(rets)
    for i in range(8):
        for j in range(8):
            ok = np.isfinite(rets[:, i]) & np.isfinite(rets[:, j])
            assert n[i, j] == ok.sum()
            if i != j:
                expected = np.corrcoef(rets[ok, i], rets[ok, j])[0, 1]
                assert corr[i, j] == pytest.approx(expected, abs=1e-10)


def test_undefined_pairs_are_nan():
    rets = np.array([[0.01, 0.0, np.nan], [0.02, 0.0, 0.01], [-0.01, 0.0, np.nan]])
    corr, _ = pairwise_corr(rets)
    assert np.isnan(corr[0, 1])  # column 1 has no variance
    assert np.isnan(corr[0, 2])  # only one shared row


def test_leave_one_out_mean_skips_the_column_and_gaps():
    rets = np.array([[1.0, 2.0, 3.0], [1.0, np.nan, 3.0], [np.nan, np.nan, 3.0]])
    m = leave_one_out_mean(rets)
    assert m[0].tolist() == [2.5, 2.0, 1.5]
    assert m[1].tolist() == [3.0, 2.0, 1.0]  # the gap is not counted as anyone's market
    assert m[2, :2].tolist() == [3.0, 3.0] and np.isnan(m[2, 2])  # no one else has a value


def test_residualize_matches_ols_and_removes_the_market():
    rng = np.random.default_rng(0)
    market = rng.normal(0, 0.01, (80, 1))
    rets = 0.001 + market * np.array([[0.5, 1.0, 1.5]]) + rng.normal(0, 0.005, (80, 3))
    resid = residualize(rets, market)
    for k in range(3):
        b, a = np.polyfit(market[:, 0], rets[:, k], 1)
        assert resid[:, k] == pytest.approx(rets[:, k] - a - b * market[:, 0], abs=1e-12)
    assert np.abs(resid.T @ (market - market.mean())).max() < 1e-12  # orthogonal to market


def test_residualize_gaps_stay_nan_and_short_columns_are_dropped():
    rng = np.random.default_rng(1)
    market = rng.normal(0, 0.01, (10, 1))
    rets = market + rng.normal(0, 0.005, (10, 2))
    rets[3, 0] = np.nan
    rets[2:, 1] = np.nan  # 2 rows left: too few to fit
    resid = residualize(rets, market)
    assert np.isnan(resid[3, 0]) and np.isfinite(np.delete(resid[:, 0], 3)).all()
    assert np.isnan(resid[:, 1]).all()


def test_neighbor_momentum_is_the_signed_pcorr_weighted_return_of_neighbors():
    # Returns over the last 2 bars: +21%, -10%, +10%, +10%.
    closes = np.array(
        [[100.0, 50.0, 20.0, 10.0], [110.0, 45.0, 20.0, np.nan], [121.0, 45.0, 22.0, 11.0]]
    )
    pcorr = np.zeros((4, 4))
    pcorr[0, 1] = pcorr[1, 0] = 0.5
    pcorr[0, 2] = pcorr[2, 0] = -0.25
    m = neighbor_momentum(pcorr, closes, 2)
    assert m[0] == pytest.approx((0.5 * -0.10 - 0.25 * 0.10) / 0.75)
    assert m[1] == pytest.approx(0.21)
    assert m[2] == pytest.approx(-0.21)  # a negative link: the neighbor's rise counts as a fall
    assert np.isnan(m[3])  # no neighbor


def test_neighbor_momentum_drops_neighbors_without_the_return():
    closes = np.array([[100.0, 50.0, 10.0], [110.0, 55.0, np.nan]])  # node 2 has no last bar
    pcorr = np.zeros((3, 3))
    pcorr[0, 1] = pcorr[1, 0] = 0.4
    pcorr[0, 2] = pcorr[2, 0] = 0.4
    m = neighbor_momentum(pcorr, closes, 1)
    assert m[0] == pytest.approx(0.10)  # node 1 only
    assert m[2] == pytest.approx(0.10)  # its own return is missing, its neighbor's is not
    assert np.isnan(neighbor_momentum(pcorr, closes, 2)).all()  # not enough history


def test_lead_lag_signal_finds_the_lag_and_passes_on_the_move_since():
    rng = np.random.default_rng(0)
    lead = rng.normal(0, 0.01, 62)
    rets = np.stack(
        [lead[2:], lead[:-2], -lead[1:-1], rng.normal(0, 0.01, 60)], axis=1
    )  # node 1 repeats node 0 two bars later; node 2 is minus node 0, one bar later
    src, dst = np.array([0, 0, 3]), np.array([1, 2, 0])
    signal, lag = lead_lag_signal(rets, src, dst, lags=4)
    assert lag[1] == 2 and signal[1] == pytest.approx(rets[-2:, 0].sum())
    assert lag[2] == 1 and signal[2] == pytest.approx(-rets[-1, 0])  # a negative lead
    assert np.isnan(signal[3]) and np.isnan(lag[3])  # no candidate leader


def test_centrality_ranks_the_hub_of_a_star_first():
    pcorr = np.zeros((5, 5))
    pcorr[0, 1:] = pcorr[1:, 0] = [0.4, -0.3, 0.2, 0.1]  # node 0 links to every other node
    pcorr[1, 2] = pcorr[2, 1] = 0.2
    degree, strength, eigen = (centrality(pcorr, k) for k in ("degree", "strength", "eigenvector"))
    assert degree.tolist() == pytest.approx([1.0, 0.5, 0.5, 0.25, 0.25])
    assert strength.tolist() == pytest.approx([1.0, 0.6, 0.5, 0.2, 0.1])
    assert eigen.argmax() == 0 and eigen.max() == pytest.approx(1.0)
    assert (eigen >= 0).all() and eigen[1] > eigen[3] > eigen[4]
    assert not centrality(np.zeros((3, 3)), "eigenvector").any()  # no edges: all 0


def _chain(n: int, bars: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Draws from a Gaussian whose precision links only i and i + 1: (draws, true links)."""
    prec = np.eye(n)
    i = np.arange(n - 1)
    prec[i, i + 1] = prec[i + 1, i] = -0.4
    draws = np.random.default_rng(seed).multivariate_normal(np.zeros(n), np.linalg.inv(prec), bars)
    return draws, (prec != 0) & ~np.eye(n, dtype=bool)


def test_glasso_ranks_the_planted_links_strongest():
    draws, truth = _chain(12, 400)
    est = glasso_partial_corr(draws, alpha=0.1, min_coverage=0.9)
    assert np.array_equal(est.pcorr, est.pcorr.T) and (np.diag(est.pcorr) == 0).all()
    k = truth.sum() // 2
    i, j = np.triu_indices(12, k=1)
    strongest = np.argsort(-np.abs(est.pcorr[i, j]))[:k]
    assert truth[i[strongest], j[strongest]].all()
    assert (est.pcorr[truth] > 0).all()  # negative precision entries: positive partial corr


def test_glasso_larger_alpha_is_sparser():
    draws, _ = _chain(12, 400)
    edges = [(glasso_partial_corr(draws, a, 0.9).pcorr != 0).sum() for a in (0.02, 0.1, 0.3)]
    assert edges[0] > edges[1] > edges[2]


def test_glasso_leaves_out_low_coverage_and_constant_columns():
    draws, _ = _chain(6, 100)
    draws[:20, 1] = np.nan  # 80% coverage
    draws[:, 4] = 0.01  # no variance
    est = glasso_partial_corr(draws, alpha=0.05, min_coverage=0.9)
    assert est.used.tolist() == [True, False, True, True, False, True]
    assert not est.pcorr[[1, 4]].any() and not est.pcorr[:, [1, 4]].any()


def _factor_returns(bars: int, n: int) -> np.ndarray:
    """Stock-like returns: a market factor, 11 sector factors and noise (corr 0.25 to 0.45)."""
    rng = np.random.default_rng(0)
    sector = rng.integers(0, 11, n)
    return (
        rng.uniform(0.7, 1.3, n) * rng.normal(0, 0.010, bars)[:, None]
        + rng.normal(0, 0.008, (bars, 11))[:, sector]
        + rng.normal(0, 0.015, (bars, n))
    )


def test_admm_matches_sklearn_where_both_converge():
    for draws in (_chain(12, 400)[0], _factor_returns(60, 40)):
        emp = np.corrcoef(draws, rowvar=False)
        for alpha in (0.05, 0.2):
            _, sk = graphical_lasso(emp, alpha, max_iter=1000, enet_tol=1e-6)
            admm, converged = glasso_admm(emp, alpha)
            assert converged
            assert np.array_equal(sk != 0, admm != 0)
            assert np.abs(admm - sk).max() < 1e-3 * np.abs(sk).max()


def test_admm_takes_over_at_the_same_alpha_when_coordinate_descent_fails(monkeypatch):
    # It used to double alpha until something converged, up to an empty graph at 1.
    rets = _factor_returns(60, 12)
    cd = glasso_partial_corr(rets, alpha=0.1, min_coverage=0.9)

    def breaks_down(*args, **kwargs):
        raise FloatingPointError("non SPD result")

    monkeypatch.setattr(stats, "graphical_lasso", breaks_down)
    admm = glasso_partial_corr(rets, alpha=0.1, min_coverage=0.9)
    assert (cd.solver, admm.solver) == ("cd", "admm")
    assert np.array_equal(cd.pcorr != 0, admm.pcorr != 0)
    assert np.abs(admm.pcorr - cd.pcorr).max() < 1e-3


def test_more_nodes_than_returns_goes_straight_to_admm():
    # Like the S&P 500 on a 60-bar window: the correlation matrix is singular.
    rets = _factor_returns(40, 80)
    est = glasso_partial_corr(rets, alpha=0.3, min_coverage=0.9)
    assert est.solver == "admm"
    assert np.isfinite(est.pcorr).all() and np.array_equal(est.pcorr, est.pcorr.T)
    assert 0 < (est.pcorr != 0).sum() < 80 * 79  # sparse, not empty


def test_degree_counts_only_nodes_in_the_estimate():
    pcorr = np.zeros((4, 4))
    pcorr[0, 1] = pcorr[1, 0] = 0.3
    assert centrality(pcorr, "degree") == pytest.approx([1 / 3, 1 / 3, 0, 0])
    used = np.array([True, True, True, False])  # node 3 had too little data
    assert centrality(pcorr, "degree", used) == pytest.approx([1 / 2, 1 / 2, 0, 0])


def test_rewired_edges_keep_degrees_and_slots_but_not_pairs():
    rng = np.random.default_rng(0)
    n = 40
    i, j = np.triu_indices(n, k=1)
    keep = rng.random(len(i)) < 0.15
    src, dst = i[keep], j[keep]
    a, b = rewire_edges(src, dst, np.random.default_rng(1))
    assert np.array_equal(
        np.bincount(np.r_[a, b], minlength=n), np.bincount(np.r_[src, dst], minlength=n)
    )
    assert (a != b).all()
    pairs = {(min(x, y), max(x, y)) for x, y in zip(a.tolist(), b.tolist(), strict=True)}
    assert len(pairs) == len(a)  # no repeated pair
    before = {(int(x), int(y)) for x, y in zip(src, dst, strict=True)}
    assert len(pairs & before) < 0.3 * len(a)  # mostly new pairs
    again = rewire_edges(src, dst, np.random.default_rng(1))
    assert np.array_equal(a, again[0]) and np.array_equal(b, again[1])
