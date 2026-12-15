"""Load config/config.yaml, the selected config/graphs/<graph>.yaml, and machine.yaml."""

import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
# config.yaml blocks a graph file may override, key by key.
GRAPH_OVERRIDES = ("eval", "backtest")


def load_config() -> dict:
    cfg = yaml.safe_load((CONFIG_DIR / "config.yaml").read_text()) or {}
    machine_path = CONFIG_DIR / "machine.yaml"
    machine = (yaml.safe_load(machine_path.read_text()) or {}) if machine_path.exists() else {}
    cfg = {**cfg, "data_root": "data", **machine}
    if name := cfg.get("graph"):
        graph = yaml.safe_load((CONFIG_DIR / "graphs" / f"{name}.yaml").read_text())
        for block in GRAPH_OVERRIDES:
            cfg |= _overridden(cfg, block, graph.pop(block, None), name)
        cfg["graph"] = {"name": name, **graph}
    return cfg


def _overridden(cfg: dict, block: str, own: dict | None, name: str) -> dict:
    """`{block: shared settings with the graph file's on top}`; nothing if it sets none."""
    if not own:
        return {}
    shared = cfg.get(block) or {}
    if unknown := sorted(own.keys() - shared.keys()):
        raise ValueError(
            f"config/graphs/{name}.yaml {block}: unknown keys {unknown}; "
            f"valid: {sorted(shared)} (config/config.yaml)"
        )
    return {block: shared | own}


def mlflow_tracking_uri() -> str:
    """Local MLflow store shared by `gnns train` and `gnns report` (gitignored)."""
    return f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def git_sha() -> str:
    """HEAD, suffixed -dirty if src/ has uncommitted changes (config edits don't count)."""

    def git(*args: str) -> str:
        cmd = ["git", *args]
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout

    dirty = git("status", "--porcelain", "--", "src").strip()
    return git("rev-parse", "HEAD").strip() + ("-dirty" if dirty else "")
