"""The date range the datasets are built for: a warm-up before `data.start`, to `data.end`.

`data.start` is the first date the pipeline evaluates (its first snapshot). Every dataset
starts earlier, by the longest lookback anything needs (`warmup_bars`), so features and
adv windows are complete on that first date. The warm-up is converted to calendar days
generously (`DAYS_PER_BAR` covers weekends and holidays), so the built data holds at least
that many bars before `data.start`; `gnns build-graphs` checks it.
"""

import math
from datetime import date, timedelta
from pathlib import Path

import yaml

from gnns.data import universes

DAYS_PER_BAR = 1.5  # calendar days per daily bar: about 1.45 on average, plus room


def warmup_bars(cfg: dict, config_dir: Path) -> int:
    """The longest lookback any construction or universe needs, in bars: each graph file's
    `features.min_history_bars` (which covers its feature and builder windows), the
    selected graph's (it may be raised in memory, e.g. by a sweep), and the longest
    `adv_windows` of each configured membership universe."""
    need = []
    for path in sorted((config_dir / "graphs").glob("*.yaml")):
        graph = yaml.safe_load(path.read_text()) or {}
        need.append((graph.get("features") or {}).get("min_history_bars", 0))
    if isinstance(cfg.get("graph"), dict):
        need.append((cfg["graph"].get("features") or {}).get("min_history_bars", 0))
    for name in cfg["data"]["universes"]:
        spec = universes.spec(name, config_dir)
        if spec["kind"] == "membership":
            need.append(max(spec["adv_windows"]))
    return max(need, default=0)


def build_start(cfg: dict, config_dir: Path) -> date:
    """The first date every dataset is built (and the WRDS extracts fetched) from:
    `data.start` minus the warm-up, in calendar days."""
    days = math.ceil(warmup_bars(cfg, config_dir) * DAYS_PER_BAR)
    return cfg["data"]["start"] - timedelta(days=days)
