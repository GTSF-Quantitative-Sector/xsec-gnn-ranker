"""The `gnns` command. Each pipeline stage is a subcommand."""

import argparse
import logging
import statistics

import polars as pl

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
    cmp = sub.add_parser(
        "compare", help="compare sweeps' combinations on validation IC, paired by fold"
    )
    cmp.add_argument("run_ids", nargs="+", help="sweep parent run ids; the first is the reference")
    cmp.add_argument("--csv", help="also write the full table (with per-fold ICs) to this file")
    cmp.add_argument(
        "--on",
        choices=["target", "return"],
        default="target",
        help="validation IC against each sweep's training target (default) or the forward "
        "return (to compare sweeps trained on different targets)",
    )
    ev = sub.add_parser(
        "evaluate", help="evaluate a sweep's final runs on the test periods, seeds averaged"
    )
    ev.add_argument("run_id", help="a gnns sweep's parent run id, or one gnns train run")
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
        _build_graphs(cfg)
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
    elif args.command == "compare":
        _compare(args.run_ids, args.csv, "val_ic_return" if args.on == "return" else "val_ic")
    elif args.command == "evaluate":
        _evaluate(args.run_id, cfg)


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


def _build_graphs(cfg: dict) -> None:
    from gnns.train.walk_forward import walk_forward

    snaps, _, prices = build_snapshots(cfg)
    nodes = [len(s.node_ids) for s in snaps]
    edges = [s.edge_index.shape[1] for s in snaps]
    print(f"{cfg['graph']['name']}: {len(snaps)} snapshots")
    print(f"  {snaps[0].timestamp} to {snaps[-1].timestamp}")
    print(
        f"  nodes {min(nodes)}-{max(nodes)} (median {statistics.median(nodes):g}), "
        f"edges {min(edges)}-{max(edges)}"
    )
    axis = prices["timestamp"].unique().sort()
    folds = walk_forward(
        axis.filter(axis >= snaps[0].timestamp), cfg["walk_forward"], cfg["horizon_bars"]
    )
    for i, f in enumerate(folds, start=1):
        periods = ", ".join(
            f"{p} {getattr(f, f'{p}_start'):%Y-%m-%d}..{getattr(f, f'{p}_end'):%Y-%m-%d}"
            for p in ("train", "val", "test")
        )
        print(f"  fold {i}: {periods}{' (held out)' if f.holdout else ''}")


def _table(df: pl.DataFrame) -> str:
    """A whole table as plain-text Markdown, ready to paste into an issue."""
    with pl.Config(
        tbl_formatting="ASCII_MARKDOWN",
        tbl_hide_column_data_types=True,
        tbl_hide_dataframe_shape=True,
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=1000,
        fmt_str_lengths=200,
        float_precision=4,
    ):
        return str(df)


def _compare(run_ids: list[str], csv: str | None, on: str) -> None:
    from gnns.eval.compare import compare

    table, changed = compare(run_ids, on)
    if csv:
        table.write_csv(csv)
    for (stage,), part in table.group_by("stage", maintain_order=True):
        print(f"\nStage {stage} ({part['model'][0]}): validation IC, seeds averaged per fold;")
        print("diff = combination minus the reference, with its 95% CI over folds\n")
        print(_table(part.select(pl.exclude("stage", "model", "t", r"^F\d+$"))))
    for run_id, settings in changed.items():
        print(f"\n{run_id[:8]} differs from {run_ids[0][:8]} in: {settings or 'nothing'}")


def _evaluate(run_id: str, cfg: dict) -> None:
    from gnns.eval.evaluate import evaluate

    e = evaluate(run_id, cfg["data_root"])
    print("\nTest IC and quantiles (unseen = test dates in no fold's validation period)\n")
    print(_table(e.scores))
    levels = "ann_return|sharpe|ir|ir_t|ir_p_one_sided|ir_t_vs_universe"
    keep = rf"^(portfolio|turnover_annual|break_even_bps|({levels})_\d.*)$"
    print("\nPortfolios, net of each cost level\n")
    print(_table(e.portfolios.select(pl.col(keep))))
    print(f"\nmodel minus baseline test IC, paired by fold: {e.lift}")
    print(f"tables and charts logged to run {run_id} under evaluation/")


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
