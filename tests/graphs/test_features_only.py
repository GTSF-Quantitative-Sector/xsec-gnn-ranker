from dataclasses import fields
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest
import torch
from torch_geometric.loader import DataLoader

from gnns.data import store
from gnns.data.snapshot import GraphSnapshot
from gnns.eval.importance import permutation_importance
from gnns.graphs.build import build_snapshots
from gnns.graphs.features_only import COLUMNS
from gnns.graphs.stats import market_model
from gnns.train.dataset import build_dataset
from gnns.train.losses import listmle
from gnns.train.models import build_model
from gnns.train.trainer import predict, train_fold
from tests.data.test_store import MANIFEST

T0 = datetime(2024, 1, 1, 16, tzinfo=ZoneInfo("America/New_York"))
DAYS, IDS = 40, ("100", "200", "300", "400")
PARAMS = {
    "beta_bars": 10,
    "idio_bars": 6,
    "amihud_bars": 4,
    "adv_short_bars": 2,
    "adv_long_bars": 5,
}


def _write(root, days: int = DAYS, drop: tuple[str, int] | None = None, **null) -> dict:
    """A 4-stock membership universe and SPY, `days` bars long. `drop` = (security, day) with
    no price bar; `null` = {column: security} whose universe values are missing."""
    rng = np.random.default_rng(0)
    stamps = [T0 + timedelta(days=i) for i in range(DAYS)]
    mkt = rng.normal(0, 0.01, DAYS)
    bars, table = [], []
    for k, name in enumerate(IDS):
        closes = 50 * np.cumprod(1 + (0.5 + 0.5 * k) * mkt + rng.normal(0, 0.005, DAYS))
        dollars = 1e6 * (k + 1) * rng.uniform(0.5, 1.5, DAYS)
        for i, c in enumerate(closes):
            if (name, i) != drop:
                bars.append((stamps[i], name, *[float(c)] * 4, 100.0))
            row = {
                "timestamp": stamps[i],
                "security_id": name,
                "list_date": stamps[0].date(),
                "member": True,
                "company": name,
                "dollar_volume": float(dollars[i]),
                "adv_2": float(dollars[max(0, i - 1) : i + 1].mean()),
                "adv_5": float(dollars[max(0, i - 4) : i + 1].mean()),
                "mktcap": 1e9 * (k + 1),
            }
            table.append(row | {c: None for c, s in null.items() if s == name})
    spy = [
        (s, "SPY", *[float(c)] * 4, 1.0) for s, c in zip(stamps, np.cumprod(1 + mkt), strict=True)
    ]
    last = stamps[days - 1]

    def prices(rows):
        df = pl.DataFrame(rows, schema=store.PRICE_COLS, orient="row")
        return df.filter(pl.col("timestamp") <= last).sort("timestamp", "ticker")

    universe = pl.DataFrame(table, infer_schema_length=None).with_columns(
        pl.col("mktcap", "dollar_volume").cast(pl.Float64)
    )
    universe = universe.filter(pl.col("timestamp") <= last).sort("timestamp", "security_id")
    store.write(prices(bars), root / "u" / "1d", MANIFEST | {"universe": "u"})
    store.write(prices(spy), root / "bench" / "1d", MANIFEST | {"universe": "bench"})
    store.write(universe, root / "u" / "universe", MANIFEST, file="universe.parquet")
    return {
        "data_root": str(root),
        "data": {"bar": "1d"},
        "horizon_bars": 2,
        "normalize": "rank",
        "graph": {
            "name": "t",
            "builder": "features_only",
            "universe": "u",
            "sources": {
                "universe": {"path": "u/universe"},
                "market": {"path": "bench/1d", "ticker": "SPY"},
            },
            "params": PARAMS,
            "features": {"min_history_bars": 10, "list": [{"name": "momentum", "bars": 5}]},
            "extra_model_features": list(COLUMNS),
        },
    }


def _frames(root) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    return tuple(  # type: ignore[return-value]
        store.open(root / p)[0].collect() for p in ("u/1d", "u/universe", "bench/1d")
    )


def test_columns_match_hand_calculation(tmp_path):
    built = build_snapshots(_write(tmp_path))
    assert set(built.manifests) == {"prices", "universe", "market"}
    s = built.snapshots[-1]
    prices, table, spy = _frames(tmp_path)
    i, t = IDS.index("300"), s.timestamp
    got = dict(zip(s.feature_names.tolist(), s.x[i].tolist(), strict=True))

    def rets(df):
        c = df.filter(pl.col("timestamp") <= t).sort("timestamp")["close"].to_numpy()
        return c[1:] / c[:-1] - 1

    r, m = rets(prices.filter(pl.col("ticker") == "300")), rets(spy)
    u = table.filter((pl.col("security_id") == "300") & (pl.col("timestamp") <= t))
    row = u.sort("timestamp").row(-1, named=True)
    slope = np.polyfit(m[-10:], r[-10:], 1)[0]
    fit = np.polyfit(m[-6:], r[-6:], 1)
    resid = r[-6:] - np.polyval(fit, m[-6:])
    dollars = u.sort("timestamp")["dollar_volume"].to_numpy()[-4:]
    assert got["log_mktcap"] == pytest.approx(np.log(3e9))
    assert got["turnover"] == pytest.approx(row["adv_5"] / 3e9)
    assert got["abn_volume"] == pytest.approx(row["adv_2"] / row["adv_5"])
    assert got["amihud"] == pytest.approx(np.mean(np.abs(r[-4:]) / dollars))
    assert got["beta_spy"] == pytest.approx(slope)
    assert got["idio_vol"] == pytest.approx(np.sqrt((resid**2).sum() / 4))


def test_snapshots_have_no_edges_and_round_trip_through_a_file(tmp_path):
    s = build_snapshots(_write(tmp_path)).snapshots[0]
    assert s.node_ids.tolist() == list(IDS) and s.target_mask.all()
    assert s.edge_index.shape == (2, 0) and not s.feature_prescaled.any()
    s.save(tmp_path / "s.npz")
    back = GraphSnapshot.load(tmp_path / "s.npz")
    for f in fields(s):
        assert np.array_equal(getattr(s, f.name), getattr(back, f.name)), f.name


def test_no_lookahead_deleting_the_future_changes_nothing(tmp_path):
    full = build_snapshots(_write(tmp_path / "full")).snapshots
    cut = build_snapshots(_write(tmp_path / "cut", days=25)).snapshots
    assert 0 < len(cut) < len(full)
    for a, b in zip(full, cut, strict=False):
        assert a.timestamp == b.timestamp
        assert np.array_equal(a.x, b.x)


def test_missing_values_take_the_median_of_the_other_stocks(tmp_path):
    s = build_snapshots(_write(tmp_path, mktcap="200")).snapshots[-1]
    size = s.x[:, s.feature_names.tolist().index("log_mktcap")]
    assert size[1] == pytest.approx(np.median(np.log([1e9, 3e9, 4e9])))


def test_a_missing_bar_drops_only_its_own_returns(tmp_path):
    last = build_snapshots(_write(tmp_path / "a")).snapshots[-1]
    day = (last.timestamp - T0).days - 2
    gap = build_snapshots(_write(tmp_path / "b", drop=("200", day))).snapshots[-1]
    others = [0, 2, 3]
    assert np.array_equal(gap.x[others], last.x[others])
    beta = last.feature_names.tolist().index("beta_spy")
    assert gap.x[1, beta] != last.x[1, beta] and np.isfinite(gap.x).all()


def test_bad_sources_and_params_are_rejected(tmp_path):
    cfg = _write(tmp_path)
    cfg["graph"]["sources"]["universe"]["path"] = "other/universe"
    with pytest.raises(ValueError, match="must be the graph universe's table"):
        build_snapshots(cfg)
    del cfg["graph"]["sources"]["market"]
    with pytest.raises(ValueError, match=r"needs sources \['market'\]"):
        build_snapshots(cfg)
    cfg = _write(tmp_path)
    cfg["graph"]["sources"]["market"]["ticker"] = "QQQ"
    with pytest.raises(ValueError, match="no QQQ"):
        build_snapshots(cfg)
    cfg = _write(tmp_path)
    cfg["graph"]["features"]["min_history_bars"] = 9  # beta_bars needs 10
    with pytest.raises(ValueError, match="price window"):
        build_snapshots(cfg)


@pytest.mark.parametrize("spec", [{"name": "linear"}, {"name": "mlp", "hidden": [4, 2]}])
def test_models_train_and_importance_skips_the_missing_edges(tmp_path, spec):
    cfg = _write(tmp_path)
    snaps = build_snapshots(cfg).snapshots
    rng = np.random.default_rng(1)
    labels = pl.DataFrame(
        [(s.timestamp, n, float(rng.normal())) for s in snaps for n in s.node_ids],
        schema=["timestamp", "ticker", "fwd_return"],
        orient="row",
    )
    data = build_dataset(snaps, labels, snaps[0].timestamp, snaps[-1].timestamp, cfg)
    batch = next(iter(DataLoader(data, batch_size=3)))  # type: ignore[arg-type]
    assert batch.num_nodes == 12 and batch.edge_index.shape == (2, 0)
    torch.manual_seed(0)
    train_cfg = {"lr": 0.01, "batch_size": 4, "max_epochs": 2, "patience": 2, "seed": 0}
    model, hist = train_fold(
        build_model(spec, data[0]), data[:-4], data[-4:], train_cfg, listmle, "cpu"
    )
    assert len(hist) == 2 and predict(model, data[-4:], "cpu").height == 16
    names = ["momentum_5", *COLUMNS]
    assert list(permutation_importance(model, data[-4:], names, 1, "cpu")) == names


def test_market_model_needs_half_the_window():
    m = np.linspace(-0.02, 0.02, 8)
    y = np.column_stack([2 * m + 0.001, m, m])
    y[:5, 1] = np.nan  # 3 of 8 usable
    y[:4, 2] = np.nan  # 4 of 8 usable
    beta, idio = market_model(y, m)
    assert beta[[0, 2]].tolist() == pytest.approx([2.0, 1.0]) and np.isnan(beta[1])
    assert idio[0] == pytest.approx(0, abs=1e-12) and np.isnan(idio[1])
    assert np.isnan(market_model(y, np.zeros(8))[0]).all()  # a flat market has no beta
