import numpy as np
import pytest

from gnns.graphs.stats import glasso_partial_corr, leave_one_out_mean, pairwise_corr, residualize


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


def test_glasso_singular_input_raises_alpha_until_it_converges():
    rets = np.random.default_rng(2).normal(size=(60, 200))  # more columns than rows
    est = glasso_partial_corr(rets, alpha=0.01, min_coverage=0.9)
    assert est.alpha > 0.01
    assert np.isfinite(est.pcorr).all() and np.array_equal(est.pcorr, est.pcorr.T)
