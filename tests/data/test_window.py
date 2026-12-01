from datetime import date

from gnns.data import window


def _config(tmp_path, graphs: dict[str, int], adv: list[int] | None = None):
    (tmp_path / "graphs").mkdir()
    (tmp_path / "universes").mkdir()
    for name, bars in graphs.items():
        (tmp_path / "graphs" / f"{name}.yaml").write_text(
            f"features:\n  min_history_bars: {bars}\n"
        )
    (tmp_path / "universes" / "etfs.yaml").write_text("kind: list\ntickers: [XLE]\n")
    m = "kind: membership\n" + (f"adv_windows: {adv}\n" if adv else "")
    (tmp_path / "universes" / "m.yaml").write_text(m)
    return {"data": {"start": date(2010, 1, 1), "universes": ["etfs", "m"]}}


def test_the_warm_up_is_the_longest_lookback_of_any_graph_or_adv_window(tmp_path):
    cfg = _config(tmp_path, {"a": 60, "b": 252})
    assert window.warmup_bars(cfg, tmp_path) == 252
    cfg = {"data": cfg["data"], "graph": {"features": {"min_history_bars": 300}}}
    assert window.warmup_bars(cfg, tmp_path) == 300  # the selected graph, raised in memory


def test_adv_windows_count_and_default_to_the_universe_default(tmp_path):
    cfg = _config(tmp_path, {"a": 10})
    assert window.warmup_bars(cfg, tmp_path) == 63
    (tmp_path / "universes" / "m.yaml").write_text("kind: membership\nadv_windows: [20, 126]\n")
    assert window.warmup_bars(cfg, tmp_path) == 126


def test_the_build_starts_the_warm_up_in_calendar_days_before_data_start(tmp_path):
    cfg = _config(tmp_path, {"a": 252})
    # 252 bars x 1.5 days = 378 days: comfortably more than a year of sessions.
    assert window.build_start(cfg, tmp_path) == date(2008, 12, 19)
