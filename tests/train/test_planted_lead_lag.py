"""Planted lead-lag: half the nodes repeat another node's bars LAG bars later, run through
the real Dataset, the `leadlag` and `lstm` models, ListMLE and the Trainer.

Every snapshot draws fresh series, so only the bars themselves show who leads: a
follower's recent bars match its leader's bars LAG bars earlier. A follower's label is the
sum of its next LAG bars, which repeat its leader's last LAG bars, already known at t.
Leaders' labels are noise. Each node has CANDIDATES candidate leaders in random order, the
true one among them for followers. The `lstm` baseline sees each node's own bars only.
"""

from datetime import timedelta

import numpy as np
import polars as pl
import torch

from gnns.data.snapshot import GraphSnapshot
from gnns.eval.metrics import daily_ic, ic_summary
from gnns.train.dataset import build_dataset
from gnns.train.losses import listmle
from gnns.train.models import LeadLagRanker, build_model
from gnns.train.trainer import predict, train_fold
from tests.train.test_planted_signal import T0, TRAIN

PAIRS, SEQ, LAG, CANDIDATES = 6, 8, 2, 3
N = 2 * PAIRS  # leaders 0 .. PAIRS-1; follower PAIRS + m trails leader m
NAMES = [f"ret_{k}" for k in range(SEQ)]


def make_data(n_dates: int, rho: float, seed: int, lead: bool = True):
    rng = np.random.default_rng(seed)
    ids = np.array([f"N{i:02d}" for i in range(N)])
    snaps, rows = [], []
    for d in range(n_dates):
        t = T0 + timedelta(days=7 * d)
        # Days 0 .. LAG+SEQ-1 are the leaders' history and the window (the last SEQ, ending
        # at t); the LAG days after t are the label's.
        a, b = rng.normal(size=(2, PAIRS, LAG + SEQ + LAG))
        if lead:
            b[:, LAG:] = rho * a[:, :-LAG] + np.sqrt(1 - rho**2) * b[:, LAG:]
        series = np.vstack([a, b])
        bars = series[:, LAG + SEQ - 1 :: -1][:, :SEQ]  # newest first: k = 0 is t
        edges = []
        for i in range(N):
            true = [i - PAIRS] if i >= PAIRS else []
            pool = [j for j in range(N) if j != i and j not in true]
            pick = [*rng.choice(pool, size=CANDIDATES - len(true), replace=False), *true]
            edges += [(int(j), i) for j in rng.permutation(pick)]
        ei = np.array(edges, dtype=np.int64).T
        e = ei.shape[1]
        snaps.append(
            GraphSnapshot(
                timestamp=t,
                node_ids=ids,
                node_type=np.zeros(N, dtype=np.int64),
                node_type_names=("equity",),
                target_mask=np.ones(N, dtype=bool),
                x=np.hstack([rng.normal(size=(N, 1)), bars]).astype(np.float32),  # f_0: noise
                feature_names=np.array(["f_0", *NAMES]),
                feature_owner=np.zeros(1 + SEQ, dtype=np.int64),
                edge_index=ei,
                edge_weight=np.ones(e, dtype=np.float32),
                edge_type=np.zeros(e, dtype=np.int64),
                edge_type_names=("candidate_leader",),
                edge_attr=np.zeros((e, 0), dtype=np.float32),
                edge_attr_names=np.array([], dtype=str),
            )
        )
        label = series[:, LAG + SEQ :].sum(axis=1)
        rows += [(t, n, float(v)) for n, v in zip(ids, label, strict=True)]
    labels = pl.DataFrame(rows, schema=["timestamp", "ticker", "fwd_return"], orient="row")
    graph = {"features": {"list": [{"name": "f", "k": 0}]}, "extra_model_features": NAMES}
    return build_dataset(
        snaps, labels, T0, snaps[-1].timestamp, {"graph": graph, "normalize": "rank"}
    )


def fit(name: str, data, n_train: int = 150, n_val: int = 30, **params):
    """Train on the first n_train samples, early-stop on the next n_val, score the rest."""
    torch.manual_seed(0)
    spec = {"name": name, "seq_bars": SEQ, "channels": 1, "hidden": 16} | params
    train, val = data[:n_train], data[n_train : n_train + n_val]
    model, _ = train_fold(build_model(spec, train[0]), train, val, TRAIN, listmle, "cpu")
    return model, ic_summary(daily_ic(predict(model, data[n_train + n_val :], "cpu")))


def found(model, data, exact_lag: bool = True) -> float:
    """Share of (date, follower) whose heaviest pair is its own leader at lag LAG (any lag
    with `exact_lag=False`)."""
    assert isinstance(model, LeadLagRanker)
    model.eval()
    hits = []
    for d in data:
        sel = model.leaders(d)
        for f in range(PAIRS, N):
            mine = sel.follower == f
            best = sel.weight[mine].argmax()
            leader, lag = sel.leader[mine][best].item(), sel.lag[mine][best].item()
            hits.append(leader == f - PAIRS and (lag == LAG or not exact_lag))
    return float(np.mean(hits))


# Scoring each follower by its true leader's last LAG bars, as the model sees them, gives a
# test IC of 0.51 on this data: the ceiling.


def test_leadlag_finds_each_leader_and_lag_and_beats_the_lstm():
    data = make_data(240, rho=0.9, seed=0)
    model, lead = fit("leadlag", data, lags=3, top_k=2)
    _, own = fit("lstm", data)
    assert lead["mean_ic"] > 0.25 and lead["ic_t"] > 6
    assert abs(own["mean_ic"]) < 0.1
    assert found(model, data[180:]) > 0.7


def test_leadlag_learns_to_trust_an_informative_edge_weight():
    """Weight 1 on the true leader's edge, 0 on the others: the |pcorr| prior's path."""
    data = make_data(240, rho=0.9, seed=0)
    for d in data:
        src, dst = d["edge_index"]
        d.edge_weight = ((dst >= PAIRS) & (src == dst - PAIRS)).float()
    model, r = fit("leadlag", data, lags=3, top_k=2)
    assert r["mean_ic"] > 0.35
    # The leader, not the lag: with top_k 2 some seeds split lag 2 into lags 1 and 3
    # (same IC), so the exact lag is not identified here.
    assert found(model, data[180:], exact_lag=False) > 0.95


def test_leadlag_invents_nothing_without_a_lead():
    _, r = fit("leadlag", make_data(240, rho=0.9, seed=0, lead=False), lags=3, top_k=2)
    assert abs(r["mean_ic"]) < 0.15 and abs(r["ic_t"]) < 3
