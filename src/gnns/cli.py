"""The `gnns` command. Each pipeline stage is a subcommand."""

import argparse
import logging

from gnns.config import load_config
from gnns.data.build import build, build_universe
from gnns.graphs.build import build_snapshots


def main() -> None:
    parser = argparse.ArgumentParser(prog="gnns")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "fetch-wrds", help="fetch the WRDS extracts the sp500 universe is built from (Duo)"
    )
    sub.add_parser(
        "build-universe",
        help="build the sp500 universe table, raw bars and delistings (Massive bars)",
    )
    sub.add_parser("build-data", help="fetch, adjust, validate and write the configured datasets")
    sub.add_parser(
        "check-data",
        help="run the data checks on the built sp500 data; list open issues in its checks.csv",
    )
    sub.add_parser("build-graphs", help="build the configured graph's snapshots and summarize them")
    sub.add_parser("train", help="train model + baseline on search folds; log metrics to MLflow")
    sub.add_parser(
        "sweep", help="grid-search the GNN, then the baseline, on search folds (graph sweep:)"
    )
    rep = sub.add_parser("report", help="make evaluation charts for one MLflow run")
    rep.add_argument("run_id", help="MLflow run id, as printed by gnns train or shown in mlflow ui")
    bt = sub.add_parser("backtest", help="backtest one MLflow run's predictions net of costs")
    bt.add_argument("run_id", help="MLflow run id, as printed by gnns train or shown in mlflow ui")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    if args.command == "fetch-wrds":
        from gnns.data import wrds

        for dest in wrds.fetch(cfg):
            print(f"wrote {dest}")
    elif args.command == "build-universe":
        for dest in build_universe(cfg):
            print(f"wrote {dest}")
    elif args.command == "build-data":
        for dest in build(cfg):
            print(f"wrote {dest}")
    elif args.command == "check-data":
        _check_data(cfg)
    elif args.command == "build-graphs":
        snaps = build_snapshots(cfg).snapshots
        nodes = [len(s.node_ids) for s in snaps]
        edges = [s.edge_index.shape[1] for s in snaps]
        print(f"{cfg['graph']['name']}: {len(snaps)} snapshots")
        print(f"  {snaps[0].timestamp} to {snaps[-1].timestamp}")
        print(f"  nodes {min(nodes)}-{max(nodes)}, edges {min(edges)}-{max(edges)}")
    elif args.command == "train":
        from gnns.train.run import run  # torch and mlflow load only for this command

        run_id = run(cfg)
        print(f"MLflow run {run_id}")
        _after_run(run_id, cfg)
        print("browse runs: mlflow ui --backend-store-uri sqlite:///mlflow.db")
    elif args.command == "sweep":
        _sweep(cfg)
    elif args.command == "report":
        _report(args.run_id, cfg)
    elif args.command == "backtest":
        _backtest(args.run_id, cfg)


def _check_data(cfg: dict) -> None:
    from gnns.data import checks

    r = checks.run(cfg)
    m = r.match
    print(
        "CRSP return match on member sessions: "
        + ", ".join(f"{k} {v:.4f}" for k, v in m.items() if k != "compared")
        + f" of {int(m['compared']):,}"
    )
    print(f"{'check':<28} {'open':>5} {'accepted':>8}  what it lists")
    for (name, about, _), row in zip(checks.CHECKS, r.counts.iter_rows(named=True), strict=True):
        print(f"{name:<28} {row['open']:>5} {row['accepted']:>8}  {about}")
    print(f"{r.issues.height} open issues -> {r.path}")


def _after_run(run_id: str, cfg: dict) -> None:
    """What every command that produces a run does next: backtest it, then chart it.
    `gnns train` calls it on its run; `gnns sweep` on its final runs only, so test-period
    results never drive selection."""
    from gnns.eval.backtest_run import BenchmarksMissing

    try:
        _backtest(run_id, cfg)
    except BenchmarksMissing as e:
        print(f"backtest skipped: {e}")
    _report(run_id, cfg)


def _sweep(cfg: dict) -> None:
    from gnns.train.sweep import frozen_yaml, sweep  # torch and mlflow load only here

    result = sweep(cfg)
    s = result.summary
    print(f"MLflow sweep run {result.parent_run_id}")
    for key in ("stage_1", "stage_2"):
        st = s[key]
        print(
            f"  {st['role']} ({st['label']}): best of {st['combinations']} combinations "
            f"[{st['winner_name']}], val IC {st['val_ic']:.4f} "
            f"(sd {st['val_ic_sd_over_seeds']:.4f} over seeds), "
            f"best in {st['folds_won']} of {st['folds']} folds"
        )
    print(f"  val lift {s['val_lift']:.4f}, test lift {s['test_lift']:.4f} (mean over seeds)")
    for run_id in result.final_run_ids:
        print(f"final run {run_id}")
        _after_run(run_id, cfg)
    print("\nPaste into the graph file to freeze the tuned values:\n")
    print(frozen_yaml(result.frozen, cfg["graph"]["name"], result.parent_run_id))
    print("browse runs: mlflow ui --backend-store-uri sqlite:///mlflow.db")


def _backtest(run_id: str, cfg: dict) -> None:
    from gnns.eval.backtest_run import backtest, summary_lines

    results = backtest(run_id, cfg)
    print(f"backtest logged to run {run_id}:")
    print("\n".join(summary_lines(results, cfg["backtest"]["cost_bps"])))


def _report(run_id: str, cfg: dict) -> None:
    from gnns.eval.report import report

    for name in report(run_id, cfg["data_root"]):
        print(f"logged {name} to run {run_id}")
