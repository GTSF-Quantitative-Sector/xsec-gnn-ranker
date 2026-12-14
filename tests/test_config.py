import pytest

import gnns.config as config


def test_machine_yaml_selects_construction_before_it_is_resolved(tmp_path, monkeypatch):
    (tmp_path / "graphs").mkdir()
    (tmp_path / "config.yaml").write_text("graph: shared\nnormalize: rank\n")
    (tmp_path / "machine.yaml").write_text("graph: local\nnormalize: zscore\n")
    (tmp_path / "graphs" / "shared.yaml").write_text("builder: shared_builder\n")
    (tmp_path / "graphs" / "local.yaml").write_text("builder: local_builder\n")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)

    cfg = config.load_config()

    assert cfg["graph"] == {"name": "local", "builder": "local_builder"}
    assert cfg["normalize"] == "zscore"
    assert cfg["data_root"] == "data"


def test_without_machine_yaml_uses_shared_construction(tmp_path, monkeypatch):
    (tmp_path / "graphs").mkdir()
    (tmp_path / "config.yaml").write_text("graph: shared\n")
    (tmp_path / "graphs" / "shared.yaml").write_text("builder: shared_builder\n")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)

    cfg = config.load_config()

    assert cfg["graph"] == {"name": "shared", "builder": "shared_builder"}
    assert cfg["data_root"] == "data"


SHARED = (
    "graph: g\neval: {quantiles: 11}\nbacktest: {top_k: 3, exit_rank: null, cost_bps: [0, 3]}\n"
)


def _write_graph(tmp_path, monkeypatch, graph: str) -> None:
    (tmp_path / "graphs").mkdir()
    (tmp_path / "config.yaml").write_text(SHARED)
    (tmp_path / "graphs" / "g.yaml").write_text("builder: b\n" + graph)
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)


def test_graph_file_overrides_backtest_and_eval_key_by_key(tmp_path, monkeypatch):
    own = "backtest: {top_k: 25, exit_rank: 50}\neval: {quantiles: 20}\n"
    _write_graph(tmp_path, monkeypatch, own)
    cfg = config.load_config()
    assert cfg["backtest"] == {"top_k": 25, "exit_rank": 50, "cost_bps": [0, 3]}
    assert cfg["eval"] == {"quantiles": 20}
    assert cfg["graph"] == {"name": "g", "builder": "b"}  # one resolved value, not two


def test_graph_file_without_overrides_keeps_the_shared_blocks(tmp_path, monkeypatch):
    _write_graph(tmp_path, monkeypatch, "")
    cfg = config.load_config()
    assert cfg["backtest"] == {"top_k": 3, "exit_rank": None, "cost_bps": [0, 3]}


def test_unknown_override_keys_raise(tmp_path, monkeypatch):
    _write_graph(tmp_path, monkeypatch, "backtest: {topk: 25}\n")
    with pytest.raises(ValueError, match=r"g.yaml backtest: unknown keys \['topk'\]"):
        config.load_config()
