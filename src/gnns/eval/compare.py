"""`gnns compare <reference> [<sweep> ...]`: validation IC of sweep combinations, paired by fold.

Reads only what `gnns sweep` logged on its parent runs, and only validation results, so it
is the tool for choosing settings (docs/RESEARCH_PROTOCOL.md, "Hyperparameter selection").
Test results are `gnns evaluate`'s job.
"""

import json
import tempfile
from pathlib import Path

import mlflow
import polars as pl
import yaml
from mlflow.artifacts import download_artifacts

from gnns.config import mlflow_tracking_uri
from gnns.eval.metrics import paired_folds

# Config that fixes the folds, labels and inputs' scale: arms that differ here have
# validation ICs on different dates or data, and are not comparable.
DESIGN = ("data", "horizon_bars", "normalize", "walk_forward")


def compare(run_ids: list[str], on: str = "val_ic") -> tuple[pl.DataFrame, dict[str, dict]]:
    """Every combination of the given sweeps against the reference: the first sweep's
    winner, per stage. Returns the table (one row per sweep, stage and combination) and, per
    other sweep, the graph and training settings that differ from the first sweep's.

    `on` is the results column compared: `val_ic` (against each sweep's training target,
    the default) or `val_ic_return` (against the forward return, for sweeps trained on
    different targets). Winners are always picked on `val_ic`, as the sweep picked them.

    Seeds are averaged within each fold, then the fold differences are tested
    (`metrics.paired_folds`). Raises if the sweeps ran on different data, folds or seeds.
    """
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    if on not in ("val_ic", "val_ic_return"):
        raise ValueError(f"compare on must be val_ic or val_ic_return, got {on!r}")
    sweeps = {run_id: _load(run_id) for run_id in run_ids}
    first = run_ids[0]
    for run_id in run_ids[1:]:
        _check_comparable(first, sweeps[first], run_id, sweeps[run_id])
    rows = []
    for stage in (1, 2):
        ref = _folds(sweeps[first]["results"], stage, _winner(sweeps[first]["results"], stage), on)
        for run_id, s in sweeps.items():
            part = s["results"].filter(pl.col("stage") == stage)
            for (combo,), c in part.group_by("combo", maintain_order=True):
                folds = _folds(s["results"], stage, combo, on)  # type: ignore[arg-type]
                seeds = c.group_by("seed").agg(pl.col(on).mean())[on]
                kept = c["kept_epoch"]
                rows.append(
                    {
                        "stage": stage,
                        "model": c["label"][0],
                        "sweep": run_id[:8],
                        "combination": c["name"][0],
                        on: sum(folds) / len(folds),
                        "sd_seeds": seeds.std() if len(seeds) > 1 else None,
                        "kept_epoch_median": kept.median(),
                        "kept_epoch_max": kept.max(),
                        "reference": run_id == first
                        and combo == _winner(sweeps[first]["results"], stage),
                        **paired_folds(folds, ref),
                        **{f"F{i}": v for i, v in enumerate(folds, start=1)},
                    }
                )
    changed = {r: _changed(sweeps[first]["cfg"], sweeps[r]["cfg"]) for r in run_ids[1:]}
    return pl.DataFrame(rows, infer_schema_length=None), changed


def _load(run_id: str) -> dict:
    """A finished sweep's results table, config and dataset hashes, from its parent run."""
    names = {a.path for a in mlflow.MlflowClient().list_artifacts(run_id)}
    if "results.csv" not in names:
        raise ValueError(f"run {run_id} has no results.csv: pass a finished gnns sweep's parent id")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(download_artifacts(run_id=run_id, dst_path=tmp))
        results = pl.read_csv(src / "results.csv", infer_schema_length=None)
        if "kept_epoch" not in results.columns:  # sweeps run before it was recorded
            results = results.with_columns(kept_epoch=pl.lit(None, pl.Int64))
        cfg = yaml.safe_load((src / "config.yaml").read_text())
        if "val_ic_return" not in results.columns:  # sweeps run before it was recorded
            if cfg["graph"].get("target"):
                raise ValueError(f"run {run_id} has a target: block but no val_ic_return")
            results = results.with_columns(val_ic_return=pl.col("val_ic"))  # same target
        return {
            "results": results,
            "cfg": cfg,
            "data": dataset_hashes(src),
        }


def dataset_hashes(folder: Path) -> dict[str, str]:
    """Dataset name -> sha256, from a run's downloaded `manifest_<name>.json` files."""
    return {
        p.stem.removeprefix("manifest_"): json.loads(p.read_text())["sha256"]
        for p in sorted(folder.glob("manifest_*.json"))
    }


def _check_comparable(a_id: str, a: dict, b_id: str, b: dict) -> None:
    where = f"sweeps {a_id[:8]} and {b_id[:8]} are not comparable:"
    if rebuilt := sorted(
        k for k in a["data"].keys() & b["data"].keys() if a["data"][k] != b["data"][k]
    ):
        raise ValueError(f"{where} they read different builds of {rebuilt}; rerun the older one")
    if design := [k for k in DESIGN if a["cfg"].get(k) != b["cfg"].get(k)]:
        raise ValueError(f"{where} {design} differ")
    for col in ("seed", "fold"):
        got = [sorted(x["results"][col].unique()) for x in (a, b)]
        if got[0] != got[1]:
            raise ValueError(f"{where} {col}s {got[0]} and {got[1]}")


def _winner(results: pl.DataFrame, stage: int) -> int:
    """The stage's combination with the best mean validation IC (ties: the earlier one; NaN, a
    fold without a validation IC, never wins), as in `gnns.train.sweep.better`."""
    means = results.filter(pl.col("stage") == stage).group_by("combo").agg(pl.col("val_ic").mean())
    means = means.with_columns(pl.col("val_ic").fill_nan(None))
    return means.sort("val_ic", "combo", descending=[True, False], nulls_last=True)["combo"][0]


def _folds(results: pl.DataFrame, stage: int, combo: int, on: str = "val_ic") -> list[float]:
    """Validation IC (column `on`) per fold, averaged over seeds."""
    part = results.filter((pl.col("stage") == stage) & (pl.col("combo") == combo))
    return part.group_by("fold").agg(pl.col(on).mean()).sort("fold")[on].to_list()


def _changed(a: dict, b: dict) -> dict:
    """The graph and train settings of `b` that differ from `a`'s (sweep grids aside)."""
    out = {}
    for block in ("graph", "train"):
        for key in sorted((a[block].keys() | b[block].keys()) - {"sweep"}):
            if a[block].get(key) != b[block].get(key):
                out[f"{block}.{key}"] = b[block].get(key)
    return out
