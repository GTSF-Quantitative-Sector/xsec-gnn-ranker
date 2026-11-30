import math

import pytest
import torch
from torch_geometric.data import Batch, Data

from gnns.train.losses import listmle, listmle_no_info, no_info_loss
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
