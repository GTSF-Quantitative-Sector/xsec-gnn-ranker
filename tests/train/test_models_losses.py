import math

import pytest
import torch
from torch_geometric.data import Batch, Data

from gnns.train.losses import (
    ic,
    listmle,
    listmle_no_info,
    listmle_top10,
    listmle_top10_no_info,
    no_info_loss,
)
from gnns.train.models import MODELS, build_model


def _sample(n: int = 4) -> Data:
    ei = torch.tensor([[i, j] for i in range(n) for j in range(n) if i != j]).T
    return Data(
        x=torch.randn(n, 3),
        edge_index=ei,
        edge_type=torch.arange(ei.shape[1]) % 2,  # two relations, for rgatv2
        edge_weight=torch.rand(ei.shape[1]),
        edge_attr=torch.zeros(ei.shape[1], 0),
        y=torch.randn(n),
        label_mask=torch.ones(n, dtype=torch.bool),
    )


def test_listmle_matches_hand_calculation_and_prefers_correct_order():
    y, mask, batch = (
        torch.tensor([3.0, 2.0, 1.0]),
        torch.ones(3, dtype=torch.bool),
        torch.zeros(3, dtype=torch.long),
    )
    s = torch.tensor([1.0, 0.5, 0.0])
    # -log P(order) = sum_i log(sum_{j>=i} e^{s_j}) - s_i, averaged over 3 positions.
    expected = (
        sum(math.log(sum(math.exp(v) for v in s[i:].tolist())) - s[i].item() for i in range(3)) / 3
    )
    assert listmle(s, y, mask, batch).item() == pytest.approx(expected)
    assert listmle(s, y, mask, batch) < listmle(s.flip(0), y, mask, batch)


def test_no_info_loss_is_listmle_at_equal_scores():
    for n in (2, 9, 11):
        y, mask = torch.randn(n), torch.ones(n, dtype=torch.bool)
        equal = listmle(torch.zeros(n), y, mask, torch.zeros(n, dtype=torch.long))
        assert equal.item() == pytest.approx(listmle_no_info(n))
    assert listmle_no_info(9) == pytest.approx(1.4225, abs=1e-4)
    samples = [_sample(9), _sample(11)]
    assert no_info_loss("listmle", samples) == pytest.approx(
        (listmle_no_info(9) + listmle_no_info(11)) / 2
    )


def test_top10_listmle_counts_only_the_true_top_k():
    n = 15
    y, mask, batch = (
        torch.randn(n),
        torch.ones(n, dtype=torch.bool),
        torch.zeros(n, dtype=torch.long),
    )
    s = torch.randn(n)
    order = torch.argsort(y, descending=True)
    swapped = s.clone()  # swap the scores of two names below the true top 10
    swapped[order[11]], swapped[order[13]] = s[order[13]], s[order[11]]
    assert listmle_top10(swapped, y, mask, batch).item() == pytest.approx(
        listmle_top10(s, y, mask, batch).item()
    )
    top = s.clone()  # swapping two inside the top 10 changes it
    top[order[0]], top[order[5]] = s[order[5]], s[order[0]]
    assert listmle_top10(top, y, mask, batch).item() != pytest.approx(
        listmle_top10(s, y, mask, batch).item()
    )
    small = torch.randn(6)  # <= 10 names: plain ListMLE
    y6, m6, b6 = torch.randn(6), torch.ones(6, dtype=torch.bool), torch.zeros(6, dtype=torch.long)
    assert listmle_top10(small, y6, m6, b6).item() == pytest.approx(
        listmle(small, y6, m6, b6).item()
    )
    for k in (6, 15, 96):
        yk, mk, bk = (
            torch.randn(k),
            torch.ones(k, dtype=torch.bool),
            torch.zeros(k, dtype=torch.long),
        )
        assert listmle_top10(torch.zeros(k), yk, mk, bk).item() == pytest.approx(
            listmle_top10_no_info(k), rel=1e-5
        )


def test_ic_loss_is_minus_the_rank_correlation():
    y = torch.tensor([0.03, -0.01, 0.02, 0.00, -0.04])
    mask, batch = torch.ones(5, dtype=torch.bool), torch.zeros(5, dtype=torch.long)
    ranks = torch.tensor([4.0, 1.0, 3.0, 2.0, 0.0])
    assert ic(ranks * 7 + 1, y, mask, batch).item() == pytest.approx(-1.0, abs=1e-5)
    assert ic(-ranks, y, mask, batch).item() == pytest.approx(1.0, abs=1e-5)
    # Scores proportional to the returns are not evenly spaced like ranks: a Pearson IC of
    # 0.98 here, not 1.
    assert -0.99 < ic(y, y, mask, batch).item() < -0.97
    assert ic(torch.zeros(5), y, mask, batch).item() == pytest.approx(0.0, abs=1e-6)
    # Ranks, not values: a monotone change of y changes nothing.
    s = torch.randn(5)
    assert ic(s, y, mask, batch).item() == pytest.approx(ic(s, y**3, mask, batch).item(), abs=1e-6)
    # Masked nodes ignored; snapshots in a batch kept apart (mean of the two).
    s2, y2 = (
        torch.tensor([1.0, 0.0, 9.0, 1.0, 2.0, 3.0]),
        torch.tensor([2.0, 1.0, -5.0, 1.0, 2.0, 3.0]),
    )
    m2 = torch.tensor([True, True, False, True, True, True])
    b2 = torch.tensor([0, 0, 0, 1, 1, 1])
    # Snapshot 0 has 2 labelled names (< 3, skipped); snapshot 1 is perfectly ordered.
    assert ic(s2, y2, m2, b2).item() == pytest.approx(-1.0, abs=1e-5)
    assert no_info_loss("ic", [_sample(9)]) == 0.0


def test_listmle_ignores_masked_nodes_and_keeps_snapshots_separate():
    s, y = torch.tensor([1.0, 0.0, 9.0, 1.0, 0.0]), torch.tensor([2.0, 1.0, -5.0, 2.0, 1.0])
    mask = torch.tensor([True, True, False, True, True])
    batch = torch.tensor([0, 0, 0, 1, 1])
    one = listmle(s[:2], y[:2], mask[:2], torch.zeros(2, dtype=torch.long))
    assert listmle(s, y, mask, batch).item() == pytest.approx(one.item())


# Sequence models read their last seq_bars x channels columns as each node's bars.
SEQUENCE = {
    "lstm": {"seq_bars": 3, "channels": 1},
    "leadlag": {"seq_bars": 3, "channels": 1, "lags": 2},
}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_models_score_every_node_and_learn(name):
    torch.manual_seed(0)
    batch = Batch.from_data_list([_sample(), _sample()])
    model = build_model({"name": name, "hidden": 8} | SEQUENCE.get(name, {}), _sample())
    scores = model(batch)
    assert scores.shape == (8,)
    listmle(scores, batch["y"], batch["label_mask"], batch["batch"]).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_rgatv2_keeps_relations_apart():
    torch.manual_seed(0)
    d = _sample()
    model = build_model({"name": "rgatv2", "hidden": 8}, d).eval()
    flipped = d.clone()
    flipped.edge_type = 1 - d["edge_type"]
    assert not torch.allclose(model(d), model(flipped))  # each relation has its own weights
    unknown = d.clone()
    unknown.edge_type = torch.full_like(d["edge_type"], 2)
    with pytest.raises(ValueError, match="relations"):
        model(unknown)


def test_mlp_ignores_edges():
    torch.manual_seed(0)
    d = _sample()
    model = build_model({"name": "mlp"}, d).eval()
    cut = d.clone()
    cut.edge_index = cut["edge_index"][:, :0]
    assert torch.equal(model(d), model(cut))


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="unknown model"):
        build_model({"name": "gcn"}, _sample())
