import pytest
import torch
from torch_geometric.data import Batch, Data

from gnns.train.models import LeadLagRanker, LSTMRanker

SEQ, CH = 4, 2  # bars per node, channels; one static column comes first
ALL_PAIRS = [(j, i) for i in range(4) for j in range(4) if i != j]


def _data(edges: list[tuple[int, int]], weights: list[float] | None = None, n: int = 4) -> Data:
    """Random bars; `edges` are (leader, follower) candidate pairs."""
    ei = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T
    return Data(
        x=torch.randn(n, 1 + SEQ * CH),
        edge_index=ei,
        edge_weight=torch.tensor(weights or [1.0] * len(edges)),
        edge_attr=torch.zeros(len(edges), 0),
    )


def _without_edges(d: Data) -> Data:
    bare = d.clone()
    bare.edge_index = d["edge_index"][:, :0]
    bare.edge_weight = d["edge_weight"][:0]
    bare.edge_attr = d["edge_attr"][:0]
    return bare


def _model(**params) -> LeadLagRanker:
    torch.manual_seed(0)
    spec = {"seq_bars": SEQ, "channels": CH, "hidden": 8, "lags": 3, "top_k": 2} | params
    return LeadLagRanker(1 + SEQ * CH, 1, **spec).eval()


def _column(channel: int, k: int) -> int:
    """x column of `channel`, k bars before t."""
    return 1 + channel * SEQ + k


def test_sequence_columns_become_bars_oldest_first():
    model = LSTMRanker(1 + SEQ * CH, 1, seq_bars=SEQ, channels=CH)
    x = torch.tensor([[9.0] + [10.0 * c + k for c in range(CH) for k in range(SEQ)]])
    bars = model.bars(x)
    assert bars.shape == (1, SEQ, CH)
    assert bars[0, -1].tolist() == [0.0, 10.0]  # k = 0, the bar ending at t
    assert bars[0, 0].tolist() == [3.0, 13.0]  # k = SEQ - 1


def test_each_follower_keeps_top_k_of_its_candidate_pairs():
    torch.manual_seed(1)
    d = _data(ALL_PAIRS)
    sel = _model(top_k=2).leaders(d)
    assert torch.bincount(sel.follower, minlength=4).tolist() == [2, 2, 2, 2]
    for i in range(4):
        assert 0 < sel.weight[sel.follower == i].sum().item() <= 1 + 1e-6
    assert torch.equal(d["edge_index"][0, sel.edge], sel.leader)
    assert torch.equal(d["edge_index"][1, sel.edge], sel.follower)
    assert ((sel.lag >= 1) & (sel.lag <= 3)).all()


def test_kept_weights_are_the_largest_of_a_softmax_over_all_pairs():
    torch.manual_seed(1)
    d = _data(ALL_PAIRS)
    every, kept = _model(top_k=100).leaders(d), _model(top_k=2).leaders(d)
    for i in range(4):
        w = every.weight[every.follower == i]
        assert len(w) == 3 * 3 and w.sum().item() == pytest.approx(1.0)
        two = kept.weight[kept.follower == i].sort(descending=True).values
        assert two.tolist() == pytest.approx(w.sort(descending=True).values[:2].tolist())


def _content_free(model: LeadLagRanker, lag_bias: list[float]) -> LeadLagRanker:
    """Scores that ignore the bars: 10 x edge weight, plus lag_bias."""
    with torch.no_grad():
        model.project.weight.zero_()
        model.project.bias.zero_()
        model.lag_bias.copy_(torch.tensor(lag_bias))
        model.prior.weight.fill_(10.0)
    return model


def _score_after(model: LeadLagRanker, d: Data, changes: dict[tuple[int, int], float]) -> float:
    """Node 0's score after adding `changes` {(node, column): delta} to the bars."""
    d2, x = d.clone(), d["x"].clone()
    for (node, column), delta in changes.items():
        x[node, column] += delta
    d2.x = x
    return model(d2)[0].item()


def test_a_follower_reads_only_its_chosen_leaders_bars_since_the_lag():
    torch.manual_seed(2)
    d = _data([(1, 0), (2, 0), (0, 1), (3, 2)], [0.9, 0.1, 0.5, 0.5])

    lag1 = _content_free(_model(top_k=1), [5.0, 0.0, 0.0])
    sel = lag1.leaders(d)
    first = sel.follower == 0
    assert (sel.leader[first].tolist(), sel.lag[first].tolist()) == ([1], [1])
    base = lag1(d)[0].item()
    assert _score_after(lag1, d, {(1, _column(0, 0)): 5.0}) != pytest.approx(base)
    assert _score_after(lag1, d, {(1, _column(1, 0)): 5.0}) != pytest.approx(base)
    assert _score_after(lag1, d, {(1, _column(0, 1)): 5.0}) == pytest.approx(base)  # older
    assert _score_after(lag1, d, {(2, _column(0, 0)): 5.0}) == pytest.approx(base)  # not kept
    assert _score_after(lag1, d, {(3, _column(0, 0)): 5.0}) == pytest.approx(base)  # elsewhere

    # At lag 2 the value is the sum of the leader's last 2 bars.
    lag2 = _content_free(_model(top_k=1), [0.0, 5.0, 0.0])
    sel = lag2.leaders(d)
    assert sel.lag[sel.follower == 0].tolist() == [2]
    base = lag2(d)[0].item()
    assert _score_after(lag2, d, {(1, _column(0, 1)): 5.0}) != pytest.approx(base)
    swap = {(1, _column(0, 0)): 5.0, (1, _column(0, 1)): -5.0}
    assert _score_after(lag2, d, swap) == pytest.approx(base)


def test_a_node_without_candidates_gets_no_message():
    model = _model()
    torch.manual_seed(3)
    d = _data([(1, 0), (2, 0), (0, 1)])
    assert not (model.leaders(d).follower == 3).any()
    bare = _without_edges(d)
    assert model(d)[3].item() == pytest.approx(model(bare)[3].item())
    assert model.leaders(bare).follower.numel() == 0


def test_batched_snapshots_do_not_mix():
    model = _model()
    torch.manual_seed(4)
    a = _data([(1, 0), (2, 0), (0, 1), (3, 2)])
    b = _data([(0, 3), (2, 3), (1, 2)])
    together = model(Batch.from_data_list([a, b]))
    assert torch.allclose(together, torch.cat([model(a), model(b)]), atol=1e-6)


def test_lstm_ignores_edges():
    torch.manual_seed(0)
    model = LSTMRanker(1 + SEQ * CH, 1, seq_bars=SEQ, channels=CH).eval()
    d = _data([(1, 0), (2, 0)])
    assert torch.equal(model(d), model(_without_edges(d)))


@pytest.mark.parametrize(
    "params", [{"lags": 4}, {"lags": 0}, {"top_k": 0}, {"seq_bars": 9}, {"channels": 3}]
)
def test_bad_sequence_params_raise(params):
    with pytest.raises(ValueError):
        _model(**params)
