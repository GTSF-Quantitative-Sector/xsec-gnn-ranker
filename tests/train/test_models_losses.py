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


@pytest.mark.parametrize("name", sorted(MODELS))
def test_models_score_every_node_and_learn(name):
    torch.manual_seed(0)
    batch = Batch.from_data_list([_sample(), _sample()])
    spec = {"name": name} if name == "linear" else {"name": name, "hidden": 8}
    model = build_model(spec, _sample())
    scores = model(batch)
    assert scores.shape == (8,)
    listmle(scores, batch["y"], batch["label_mask"], batch["batch"]).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_mlp_ignores_edges():
    torch.manual_seed(0)
    d = _sample()
    model = build_model({"name": "mlp"}, d).eval()
    cut = d.clone()
    cut.edge_index = cut["edge_index"][:, :0]
    assert torch.equal(model(d), model(cut))


def _widths(spec: dict) -> list[int]:
    model = build_model({"name": "mlp", **spec}, _sample())
    return [layer.out_features for layer in model.layers]  # type: ignore[misc]


def test_mlp_hidden_is_one_repeated_width_or_one_width_per_layer():
    assert _widths({}) == [32, 32]
    assert _widths({"hidden": 8}) == [8, 8]
    assert _widths({"hidden": 8, "layers": 3}) == [8, 8, 8]
    assert _widths({"hidden": [8, 16, 4]}) == [8, 16, 4]
    assert _widths({"hidden": [8, 16, 4], "layers": 3}) == [8, 16, 4]
    assert build_model({"name": "mlp", "hidden": [8, 4]}, _sample()).head.in_features == 4


def test_mlp_int_and_equivalent_list_are_the_same_model():
    models = []
    for spec in ({"hidden": 8, "layers": 2}, {"hidden": [8, 8]}):
        torch.manual_seed(0)
        models.append(build_model({"name": "mlp", "dropout": 0.0, **spec}, _sample()))
    d = _sample()
    assert torch.equal(models[0](d), models[1](d))


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ({"hidden": [8, 4], "layers": 3}, "has 2 layers but layers is 3"),
        ({"hidden": []}, "positive layer widths"),
        ({"hidden": [8, 0]}, "positive layer widths"),
    ],
)
def test_mlp_bad_hidden_lists_raise(spec, match):
    with pytest.raises(ValueError, match=match):
        build_model({"name": "mlp", **spec}, _sample())


def test_linear_is_a_weighted_sum_of_the_inputs():
    d = _sample()
    model = build_model({"name": "linear"}, d)
    assert sum(p.numel() for p in model.parameters()) == 3 + 1
    expected = d["x"] @ model.head.weight[0] + model.head.bias
    assert torch.allclose(model(d), expected)
    for arg in ("hidden", "layers", "dropout"):
        with pytest.raises(TypeError, match=arg):
            build_model({"name": "linear", arg: 1}, d)


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="unknown model"):
        build_model({"name": "gcn"}, _sample())
