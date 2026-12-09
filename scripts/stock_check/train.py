"""Train one stock-check run: a graph file from this folder, with overrides.

    python scripts/stock_check/train.py <graph> <seed> [--label L --runs-log FILE] [path=value ...]

<graph> is a file stem in this folder (glasso_largecap99, lead_lag_largecap99). Each
path=value sets a graph-file path as in a sweep grid (params.alpha=0.2), or, prefixed with
cfg., a shared config.yaml path (cfg.train.loss=ic); values are YAML. Trains the model and
its baseline like `gnns train` (search folds only), logs the MLflow run under the graph's
name, then backtests and charts it. With --label and --runs-log it appends
"<label> <seed> <run_id> exit=0" to FILE, the input analyze.py reads.
"""

import argparse
import logging
from pathlib import Path

import yaml

from gnns.cli import _after_run
from gnns.config import load_config
from gnns.train.run import run
from gnns.train.sweep import apply

HERE = Path(__file__).parent


def stock_config(graph: str, pairs: list[str]) -> dict:
    """config.yaml with this folder's graph file and the overrides applied."""
    cfg = load_config()
    cfg["graph"] = {"name": graph, **yaml.safe_load((HERE / f"{graph}.yaml").read_text())}
    overrides = {k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in pairs)}
    for key in [k for k in overrides if k.startswith("cfg.")]:
        *parents, last = key.removeprefix("cfg.").split(".")
        node = cfg
        for part in parents:
            node = node[part]
        node[last] = overrides.pop(key)
    return apply(cfg, overrides)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one stock-check run.")
    parser.add_argument("graph")
    parser.add_argument("seed", type=int)
    parser.add_argument("overrides", nargs="*", help="path=value, e.g. params.alpha=0.2")
    parser.add_argument("--label")
    parser.add_argument("--runs-log", type=Path)
    args = parser.parse_args()
    cfg = stock_config(args.graph, args.overrides)
    cfg["train"] = {**cfg["train"], "seed": args.seed}
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_id = run(cfg)
    print(f"MLflow run {run_id}", flush=True)
    if args.label and args.runs_log:
        with open(args.runs_log, "a", encoding="utf-8") as f:
            f.write(f"{args.label} {args.seed} {run_id} exit=0\n")
    _after_run(run_id, cfg)


if __name__ == "__main__":
    main()
