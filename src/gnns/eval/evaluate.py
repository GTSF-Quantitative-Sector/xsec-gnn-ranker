"""`gnns evaluate <run_id>`: the full test-period evaluation of one fixed configuration.

Takes a sweep's parent run (its final runs, one per seed) or a single run, and reports on the
search folds' test periods: each seed, the seeds averaged, and single-feature factor rankings
on the same names and dates, all through the same IC, quantile and backtest code. Everything
comes from the run's own saved config and predictions; nothing is retrained. It reports
numbers only: what counts as a pass belongs to the experiment (its issue and write-up).
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import polars as pl
import yaml
from mlflow.artifacts import download_artifacts

from gnns.config import mlflow_tracking_uri
from gnns.data.snapshot import GraphSnapshot
from gnns.eval import backtest as bt
from gnns.eval import metrics, plots
from gnns.eval.backtest_run import portfolios, reference_returns, run_backtest
from gnns.eval.compare import dataset_hashes
from gnns.graphs.build import build_snapshots
from gnns.train.walk_forward import search_folds

KEY = ["timestamp", "ticker"]


@dataclass
class Evaluation:
    scores: pl.DataFrame  # one row per ranking: IC (all and unseen dates), quantiles
    portfolios: pl.DataFrame  # one row per ranking and portfolio: the backtest metrics
    by_year: pl.DataFrame  # (ranking, year, mean_ic, ic_t, n_dates)
    by_fold: pl.DataFrame  # (ranking, fold, mean_ic)
    lift: dict[str, float]  # model minus baseline test IC, seeds averaged, paired by fold


def evaluate(run_id: str, data_root: str) -> Evaluation:
    """Evaluate the run and attach the tables and charts to it under `evaluation/`."""
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    with tempfile.TemporaryDirectory() as tmp:
        cfg, by_seed, hashes = _load(run_id, Path(tmp))
        cfg["data_root"] = data_root
        snaps, manifests, prices = build_snapshots(cfg)
        now = {name: m["sha256"] for name, m in manifests.items()}
        if rebuilt := sorted(k for k in now if hashes.get(k) != now[k]):
            raise ValueError(
                f"run {run_id} was trained on another build of {rebuilt}; its predictions "
                "can't be compared with today's data. Rerun it"
            )
        folds = search_folds(prices["timestamp"].unique().sort(), snaps[0].timestamp, cfg)
        validated = [(f.val_start, f.val_end) for f in folds]

        graph, settings = cfg["graph"], cfg["backtest"]
        labels = [graph["model"]["name"], graph["baseline"]["name"]]
        averaged = {m: metrics.seed_average([p[m] for p in by_seed.values()]) for m in labels}
        rankings = dict(averaged)
        if len(by_seed) > 1:
            rankings |= {f"{m} seed {s}": p[m] for m in labels for s, p in by_seed.items()}
        factors = cfg["eval"].get("factors") or {}
        rankings |= factor_rankings(snaps, averaged[labels[0]], factors)

        refs, _ = reference_returns(cfg, settings, data_root)
        result = tables(rankings, validated, refs, cfg)
        result.lift = metrics.paired_folds(*(_fold_ics(averaged[m]) for m in labels))

        out = Path(tmp) / "out"
        out.mkdir()
        for name in ("scores", "portfolios", "by_year", "by_fold"):
            getattr(result, name).write_csv(out / f"{name}.csv")
        (out / "lift.yaml").write_text(yaml.safe_dump(result.lift, sort_keys=False))
        for m, pred in averaged.items():
            pred.write_parquet(out / f"predictions_{m}_seed_average.parquet")
        quantiles = cfg["eval"]["quantiles"]
        cascade = {m: metrics.quantile_returns(p, quantiles) for m, p in averaged.items()}
        plots.quantile_cascade(cascade, out / "quantile_cascade.png")
        (out / "backtest").mkdir()
        bars = cfg["horizon_bars"], cfg["data"]["bar"]
        run_backtest(averaged, refs, settings, *bars, out / "backtest")
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({f"test_lift_{k}": float(v) for k, v in result.lift.items()})
            mlflow.log_artifacts(str(out), "evaluation")
    return result


def tables(
    rankings: dict[str, pl.DataFrame], validated: list, refs: pl.DataFrame, cfg: dict
) -> Evaluation:
    """The evaluation tables of several rankings of the same names and dates (`lift` left
    empty). `validated` = the folds' (start, end) validation periods: test dates inside one
    also helped choose the settings, so the IC outside them is reported too."""
    h, settings = cfg["horizon_bars"], cfg["backtest"]
    per_year = metrics.bars_per_year(cfg["data"]["bar"]) / h
    split = cfg["eval"].get("split_year")
    scores, years, by_fold = [], [], []
    for name, pred in rankings.items():
        ic = metrics.daily_ic(pred)
        unseen = metrics.ic_summary(metrics.outside(ic, validated), per_year)
        row = {"ranking": name, **metrics.ic_summary(ic, per_year)}
        row |= {f"unseen_{k}": unseen[k] for k in ("mean_ic", "ic_t", "n_dates")}
        year = pl.col("timestamp").dt.year()
        if split is not None:
            for part, keep in (("before", year < split), ("from", year >= split)):
                s = metrics.ic_summary(ic.filter(keep))
                row |= {f"{part}_{split}_{k}": s[k] for k in ("mean_ic", "ic_t")}
        scores.append(row | metrics.quantile_summary(pred, cfg["eval"]["quantiles"]))
        for (y,), part in ic.group_by(year, maintain_order=True):
            s = metrics.ic_summary(part)
            years.append({"ranking": name, "year": y} | _pick(s, "mean_ic", "ic_t", "n_dates"))
        by_fold.append(metrics.fold_ic(pred).select(pl.lit(name).alias("ranking"), pl.all()))
    traded = [
        {"portfolio": name, **bt.summarize(p, settings["cost_bps"], per_year)}
        for name, p in portfolios(rankings, refs, settings).items()
    ]
    return Evaluation(
        pl.DataFrame(scores, infer_schema_length=None),
        pl.DataFrame(traded, infer_schema_length=None),
        pl.DataFrame(years, infer_schema_length=None),
        pl.concat(by_fold),
        {},
    )


def factor_rankings(
    snaps: list[GraphSnapshot], pred: pl.DataFrame, factors: dict[str, int]
) -> dict[str, pl.DataFrame]:
    """Predictions tables scored by one snapshot column times its fixed sign (+1 or -1), on
    the names and dates of `pred`: the non-learned references. Named e.g. `+momentum_126`."""
    if not factors:
        return {}
    if bad := {k: v for k, v in factors.items() if v not in (1, -1)}:
        raise ValueError(f"eval.factors signs must be 1 or -1, got {bad}")
    if missing := sorted(factors.keys() - set(snaps[0].feature_names.tolist())):
        raise ValueError(f"eval.factors {missing} are not columns of the construction's snapshots")
    dates = set(pred["timestamp"])
    frames = []
    for s in snaps:
        if s.timestamp in dates:
            at = [s.feature_names.tolist().index(f) for f in factors]
            cols = {f: s.x[:, j] for f, j in zip(factors, at, strict=True)}
            ids = {"ticker": s.node_ids.tolist()}
            frames.append(pl.DataFrame(ids | cols).with_columns(timestamp=pl.lit(s.timestamp)))
    values = pl.concat(frames).with_columns(pl.col("timestamp").cast(pred.schema["timestamp"]))
    joined = pred.join(values, on=KEY, how="left", maintain_order="left")
    if n := joined.select(pl.col(next(iter(factors))).null_count()).item():
        raise ValueError(f"{n} predictions have no node in the rebuilt snapshots")
    return {
        f"{'+' if sign > 0 else '-'}{f}": joined.select(
            *KEY, (pl.col(f) * sign).alias("score"), "fwd_return", "fold"
        )
        for f, sign in factors.items()
    }


def _load(run_id: str, tmp: Path) -> tuple[dict, dict[int, dict[str, pl.DataFrame]], dict]:
    """(config, seed -> model -> predictions, dataset hashes) of a sweep's final runs, or of
    the run itself if it has predictions."""
    client = mlflow.MlflowClient()
    parent = client.get_run(run_id)
    finals = client.search_runs(
        [parent.info.experiment_id],
        f"tags.`mlflow.parentRunId` = '{run_id}' and tags.`sweep.stage` = 'final'",
    )
    cfg, by_seed, hashes = {}, {}, {}
    for r in [f.info.run_id for f in finals] or [run_id]:
        src = Path(download_artifacts(run_id=r, dst_path=str(tmp / r)))
        files = sorted(src.glob("predictions_*.parquet"))
        if not files:
            raise ValueError(f"run {r} has no predictions: pass a gnns sweep or gnns train run id")
        cfg = yaml.safe_load((src / "config.yaml").read_text())
        preds = {f.stem.removeprefix("predictions_"): pl.read_parquet(f) for f in files}
        by_seed[cfg["train"]["seed"]] = preds
        hashes = dataset_hashes(src)
    return cfg, dict(sorted(by_seed.items())), hashes


def _fold_ics(pred: pl.DataFrame) -> list[float]:
    return metrics.fold_ic(pred)["mean_ic"].to_list()


def _pick(d: dict, *keys: str) -> dict:
    return {k: d[k] for k in keys}
