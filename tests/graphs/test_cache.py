import numpy as np

from gnns.graphs import cache
from gnns.graphs.stats import glasso_precision


def _emp(seed: int = 0, n: int = 8) -> np.ndarray:
    return np.asarray(np.corrcoef(np.random.default_rng(seed).normal(size=(60, n)), rowvar=False))


def _entries() -> int:
    return len(list(cache.CACHE_DIR.rglob("*.npz")))


def test_a_hit_returns_exactly_what_the_solver_returned(monkeypatch):
    emp = _emp()
    first = cache.cached_precision(emp, 0.1, 60)
    assert np.array_equal(first[0], glasso_precision(emp, 0.1, 60)[0])

    def fail(*args):
        raise AssertionError("solved again")

    monkeypatch.setattr(cache, "glasso_precision", fail)
    again = cache.cached_precision(emp, 0.1, 60)
    assert np.array_equal(again[0], first[0]) and again[1] == first[1]


def test_other_data_alpha_or_window_is_a_miss():
    emp = _emp()
    cache.cached_precision(emp, 0.1, 60)
    cache.cached_precision(emp, 0.2, 60)
    cache.cached_precision(_emp(seed=1), 0.1, 60)
    cache.cached_precision(emp, 0.1, 8)  # as many nodes as returns: another solver
    assert _entries() == 4
    cache.cached_precision(emp, 0.1, 60)
    assert _entries() == 4
