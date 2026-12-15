"""`gnns evaluate` and `gnns compare` on toy sweeps, through the real sweep and MLflow."""

from datetime import timedelta
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import pytest
import yaml
from mlflow.artifacts import download_artifacts

from gnns.cli import _table
from gnns.data import store
from gnns.eval import compare as cmp
from gnns.eval import evaluate as ev
from gnns.eval import metrics
from gnns.graphs.build import build_snapshots
from gnns.train import run, sweep
from gnns.train.walk_forward import search_folds, walk_forward
from tests.data.test_store import MANIFEST
from tests.train.test_sweep import T0, toy_cfg

GRID = {
    "seeds": [0, 1],
    "model_grid": {"model.hidden": [4]},
    "baseline_grid": {"baseline.hidden": [4]},
}


@pytest.fixture
def toy(tmp_path, monkeypatch) -> dict:
    """The sweep tests' toy construction, plus benchmarks and evaluation settings."""
    cfg = toy_cfg(tmp_path, monkeypatch, GRID)
    for module in (ev, cmp):
        monkeypatch.setattr(module, "mlflow_tracking_uri", run.mlflow_tracking_uri)
    days = [T0 + timedelta(days=i) for i in range(100)]
    rng = np.random.default_rng(3)
    rows = [
        (t, k, *[float(c)] * 4, 1.0)
        for k in ("SPY", "BIL")
        for t, c in zip(days, np.cumprod(1 + rng.normal(0, 0.005, 100)), strict=True)
    ]
    bench = pl.DataFrame(rows, schema=store.PRICE_COLS, orient="row").sort("timestamp", "ticker")
    store.write(bench, tmp_path / "benchmarks" / "1d", MANIFEST | {"universe": "benchmarks"})
    cfg["eval"] = {
        "permutation_repeats": 1,
        "quantiles": 2,
        "split_year": 2025,
        "factors": {"momentum_5": 1, "volatility_5": -1},
    }
    cfg["backtest"] = {
        "top_k": 1,
        "exit_rank": 2,
        "weighting": "equal",
        "cost_bps": [0, 3],
        "benchmark": "SPY",
        "risk_free": "BIL",
    }
    return cfg


def _predictions(run_id: str, name: str) -> pl.DataFrame:
    return pl.read_parquet(download_artifacts(run_id=run_id, artifact_path=name))


def test_evaluate_a_sweep(toy):
    result = sweep.sweep(toy)
    e = ev.evaluate(result.parent_run_id, toy["data_root"])
    seeds = [f"{m} seed {s}" for m in ("gatv2", "mlp") for s in (0, 1)]
    names = ["gatv2", "mlp", *seeds, "+momentum_5", "-volatility_5"]
    assert e.scores["ranking"].to_list() == names
    assert e.portfolios["portfolio"].to_list() == [x for n in names for x in (n, f"{n}_buffered")]

    # Each seed's row is that final run's own logged test IC.
    by_name = {r["ranking"]: r for r in e.scores.iter_rows(named=True)}
    for s, run_id in enumerate(result.final_run_ids):
        logged = mlflow.get_run(run_id).data.metrics
        assert by_name[f"mlp seed {s}"]["mean_ic"] == pytest.approx(logged["mlp_mean_ic"])

    # The main row is the average of the seeds' ranks, and the lift compares those rows.
    preds = {
        m: metrics.seed_average(
            [_predictions(r, f"predictions_{m}.parquet") for r in result.final_run_ids]
        )
        for m in ("gatv2", "mlp")
    }
    assert by_name["mlp"]["mean_ic"] == pytest.approx(metrics.daily_ic(preds["mlp"])["ic"].mean())
    ics = [metrics.fold_ic(preds[m])["mean_ic"].to_list() for m in ("gatv2", "mlp")]
    assert e.lift == pytest.approx(metrics.paired_folds(*ics), nan_ok=True)

    # A factor row ranks the same names by one raw column, with its sign.
    snaps, _, prices = build_snapshots(toy)
    raw = {
        (s.timestamp, n): float(v)
        for s in snaps
        for n, v in zip(s.node_ids, s.x[:, 1], strict=True)
    }
    factor = ev.factor_rankings(snaps, preds["mlp"], {"volatility_5": -1})["-volatility_5"]
    assert factor.height == preds["mlp"].height
    assert all(
        r["score"] == -raw[r["timestamp"], r["ticker"]] for r in factor.iter_rows(named=True)
    )

    # Unseen dates: test dates that no search fold validated on.
    folds = search_folds(prices["timestamp"].unique().sort(), snaps[0].timestamp, toy)
    dates = preds["mlp"]["timestamp"].unique()
    unseen = [t for t in dates if not any(f.val_start <= t <= f.val_end for f in folds)]
    assert 0 < len(unseen) < len(dates)
    assert by_name["mlp"]["unseen_n_dates"] == len(unseen)

    names = {
        a.path.split("/")[-1]
        for a in mlflow.MlflowClient().list_artifacts(result.parent_run_id, "evaluation")
    }
    assert {"scores.csv", "portfolios.csv", "by_year.csv", "by_fold.csv", "lift.yaml"} <= names
    assert {"predictions_mlp_seed_average.parquet", "quantile_cascade.png", "backtest"} <= names
    assert "test_lift_diff" in mlflow.get_run(result.parent_run_id).data.metrics


def test_evaluate_accepts_a_single_run_and_refuses_rebuilt_data(toy, tmp_path):
    toy["train"]["max_epochs"] = 1
    run_id = run.run(toy)
    e = ev.evaluate(run_id, toy["data_root"])
    assert e.scores["ranking"].to_list() == ["gatv2", "mlp", "+momentum_5", "-volatility_5"]

    prices = store.load(tmp_path, "etfs", "1d").collect()
    changed = prices.with_columns(volume=pl.lit(1.0))
    store.write(changed, tmp_path / "etfs" / "1d", MANIFEST | {"universe": "etfs"})
    with pytest.raises(ValueError, match=r"another build of \['prices'\]"):
        ev.evaluate(run_id, toy["data_root"])


def test_bad_factors_raise(toy):
    snaps = build_snapshots(toy).snapshots
    pred = pl.DataFrame({"timestamp": [snaps[0].timestamp], "ticker": ["XLB"]})
    with pytest.raises(ValueError, match="signs must be 1 or -1"):
        ev.factor_rankings(snaps, pred, {"momentum_5": 2})
    with pytest.raises(ValueError, match=r"\['nope'\] are not columns"):
        ev.factor_rankings(snaps, pred, {"nope": 1})


def test_compare_pairs_arms_by_fold(toy):
    ref = sweep.sweep(toy)
    toy["graph"]["features"]["list"] = toy["graph"]["features"]["list"][:1]
    arm = sweep.sweep(toy)
    table, changed = cmp.compare([ref.parent_run_id, arm.parent_run_id])
    assert changed == {
        arm.parent_run_id: {
            "graph.features": {"min_history_bars": 5, "list": [{"name": "momentum", "bars": 5}]}
        }
    }
    assert table["stage"].to_list() == [1, 1, 2, 2]
    assert table["reference"].to_list() == [True, False, True, False]

    def folds(r, stage):
        path = download_artifacts(run_id=r.parent_run_id, artifact_path="results.csv")
        rows = pl.read_csv(path).filter(pl.col("stage") == stage)
        return rows.group_by("fold").agg(pl.col("val_ic").mean()).sort("fold")["val_ic"].to_list()

    for i, stage in ((1, 1), (3, 2)):
        a, b = folds(arm, stage), folds(ref, stage)
        row = table.row(i, named=True)
        expected = metrics.paired_folds(a, b)
        assert {k: row[k] for k in expected} == pytest.approx(expected, nan_ok=True)
        assert [row[f"F{k}"] for k in range(1, len(a) + 1)] == pytest.approx(a)
        assert row["kept_epoch_max"] <= 2
    assert table.row(0, named=True)["diff"] == 0
    assert not any("test" in c or c.startswith("mean_ic") for c in table.columns)  # validation only


def test_compare_on_returns_pairs_sweeps_trained_on_different_targets(toy):
    ref = sweep.sweep(toy)
    toy["graph"]["target"] = {"neutralize": ["volatility_5"]}
    arm = sweep.sweep(toy)

    def results(r):
        return pl.read_csv(download_artifacts(run_id=r.parent_run_id, artifact_path="results.csv"))

    raw, neutral = results(ref), results(arm)
    assert raw["val_ic_return"].to_list() == pytest.approx(raw["val_ic"].to_list(), nan_ok=True)
    assert neutral["val_ic_return"].to_list() != pytest.approx(neutral["val_ic"].to_list())
    table, changed = cmp.compare([ref.parent_run_id, arm.parent_run_id], on="val_ic_return")
    assert changed[arm.parent_run_id] == {"graph.target": {"neutralize": ["volatility_5"]}}
    stage1 = neutral.filter(pl.col("stage") == 1)
    folds = stage1.group_by("fold").agg(pl.col("val_ic_return").mean()).sort("fold")
    row = table.row(1, named=True)
    assert row["val_ic_return"] == pytest.approx(folds["val_ic_return"].mean())
    assert "val_ic" not in table.columns
    with pytest.raises(ValueError, match="val_ic or val_ic_return"):
        cmp.compare([ref.parent_run_id], on="ic")


def test_compare_refuses_sweeps_on_other_data_folds_or_seeds(toy, tmp_path):
    ref = sweep.sweep(toy).parent_run_id
    toy["graph"]["sweep"] = GRID | {"seeds": [0, 2]}
    with pytest.raises(ValueError, match="seeds"):
        cmp.compare([ref, sweep.sweep(toy).parent_run_id])
    toy["graph"]["sweep"] = GRID
    toy["walk_forward"]["val_bars"] = 9
    with pytest.raises(ValueError, match=r"\['walk_forward'\] differ"):
        cmp.compare([ref, sweep.sweep(toy).parent_run_id])
    toy["walk_forward"]["val_bars"] = 10
    prices = store.load(tmp_path, "etfs", "1d").collect().with_columns(volume=pl.lit(1.0))
    store.write(prices, tmp_path / "etfs" / "1d", MANIFEST | {"universe": "etfs"})
    with pytest.raises(ValueError, match=r"different builds of \['prices'\]"):
        cmp.compare([ref, sweep.sweep(toy).parent_run_id])


def test_compare_winner_is_the_sweeps_rule():
    nan = float("nan")
    rows = [(1, 0, nan), (1, 1, 0.1), (1, 2, 0.3), (1, 3, 0.3), (2, 0, 0.9)]
    results = pl.DataFrame(rows, schema=["stage", "combo", "val_ic"], orient="row")
    assert cmp._winner(results, 1) == 2


def test_compare_needs_a_sweep_parent(toy):
    toy["train"]["max_epochs"] = 1
    run_id = run.run(toy)
    with pytest.raises(ValueError, match="no results.csv"):
        cmp.compare([run_id])


def test_search_folds_are_the_folds_before_the_held_out_period(toy):
    axis = pl.Series([T0 + timedelta(days=i) for i in range(100)])
    every = walk_forward(axis, toy["walk_forward"], 1)
    search = search_folds(axis, axis[0], toy)
    assert any(f.holdout for f in every)
    assert search == [f for f in every if not f.holdout]


def test_tables_print_in_plain_ascii():
    text = _table(pl.DataFrame({"combination": ["model.hidden=[16, 8]" * 3], "val_ic": [0.01234]}))
    assert text.isascii() and "model.hidden=[16, 8]" * 3 in text


def test_shipped_configs_resolve_and_pass_the_sweep_checks(monkeypatch, tmp_path):
    """Every graph file in config/ loads, and each combination of its sweep can be built."""
    import gnns.config as config

    shared = yaml.safe_load((config.CONFIG_DIR / "config.yaml").read_text(encoding="utf-8"))
    for path in sorted((config.CONFIG_DIR / "graphs").glob("*.yaml")):
        (tmp_path / "graphs").mkdir(exist_ok=True)
        text = path.read_text(encoding="utf-8")
        (tmp_path / "graphs" / path.name).write_text(text, encoding="utf-8")
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(shared | {"graph": path.stem}))
        monkeypatch.setattr(config, "CONFIG_DIR", Path(tmp_path))
        cfg = config.load_config()
        spec = sweep.parse_spec(cfg)
        for grid in sweep.GRIDS:
            for combo in sweep.expand(spec[grid]):
                sweep.check_combo(sweep.apply(cfg, combo.overrides), grid)
