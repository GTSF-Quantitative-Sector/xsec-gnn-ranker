import pytest

from gnns.graphs import cache


@pytest.fixture(autouse=True)
def _glasso_cache_in_tmp(tmp_path, monkeypatch):
    """Tests never read or write the repo's graphical lasso cache."""
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "glasso-cache")
