"""ModelFactory: config name -> ranking model. Every model maps a snapshot to one score per node."""

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, SAGEConv


class Ranker(nn.Module):
    """`layers` message-passing (or per-node) layers, then a linear scoring head."""

    def __init__(self, layers: Sequence[nn.Module], width: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width, 1)

    def forward(self, data: Data) -> Tensor:
        h: Tensor = data.x  # type: ignore[assignment]
        for layer in self.layers:
            h = self.dropout(nn.functional.elu(self.layer_forward(layer, h, data)))
        return self.head(h).squeeze(-1)

    def layer_forward(self, layer: nn.Module, h: Tensor, data: Data) -> Tensor:
        return layer(h)


class GATv2Ranker(Ranker):
    """GATv2 attention; edge weight (plus any model edge columns) enters as edge features."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        hidden: int = 32,
        layers: int = 2,
        heads: int = 2,
        dropout: float = 0.1,
    ) -> None:
        dims = [in_dim] + [hidden * heads] * layers
        convs = [
            GATv2Conv(dims[i], hidden, heads=heads, edge_dim=edge_dim, dropout=dropout)
            for i in range(layers)
        ]
        super().__init__(convs, hidden * heads, dropout)

    def layer_forward(self, layer: nn.Module, h: Tensor, data: Data) -> Tensor:
        weight: Tensor = data.edge_weight  # type: ignore[assignment]
        attr: Tensor = data.edge_attr  # type: ignore[assignment]
        return layer(h, data.edge_index, torch.cat([weight.unsqueeze(-1), attr], dim=-1))


class RelationConv(nn.Module):
    """One layer of `rgatv2`: a GATv2 attention per relation over its own edges, summed, plus
    a linear transform of the node itself (R-GCN-style aggregation, Schlichtkrull et al.
    2018). Self loops come only from that transform, not once per relation."""

    def __init__(
        self, in_dim: int, hidden: int, heads: int, relations: int, edge_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            GATv2Conv(
                in_dim,
                hidden,
                heads=heads,
                edge_dim=edge_dim,
                dropout=dropout,
                add_self_loops=False,
            )
            for _ in range(relations)
        )
        self.root = nn.Linear(in_dim, hidden * heads)

    def forward(self, h: Tensor, edge_index: Tensor, edge_type: Tensor, edges: Tensor) -> Tensor:
        out = self.root(h)
        for r, conv in enumerate(self.convs):
            mine = edge_type == r
            out = out + conv(h, edge_index[:, mine], edges[mine])
        return out


class RelationalGATv2Ranker(Ranker):
    """GATv2 with separate attention and weights per edge type (`edge_type`, e.g. positive
    and negative partial correlation, as THGNN, Xiang et al. 2022, splits correlation by
    sign). Edge weight (plus any model edge columns) enters as edge features."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        relations: int = 2,
        hidden: int = 32,
        layers: int = 2,
        heads: int = 2,
        dropout: float = 0.1,
    ) -> None:
        if relations < 1:
            raise ValueError("need relations >= 1")
        dims = [in_dim] + [hidden * heads] * layers
        convs = [
            RelationConv(dims[i], hidden, heads, relations, edge_dim, dropout)
            for i in range(layers)
        ]
        super().__init__(convs, hidden * heads, dropout)
        self.relations = relations

    def layer_forward(self, layer: nn.Module, h: Tensor, data: Data) -> Tensor:
        edge_type: Tensor = data.edge_type  # type: ignore[assignment]
        if edge_type.numel() and int(edge_type.max()) >= self.relations:
            raise ValueError(
                f"edge_type {int(edge_type.max())} needs relations > {self.relations} "
                "(the graph's edge types, e.g. 2 with signed_edges)"
            )
        weight: Tensor = data.edge_weight  # type: ignore[assignment]
        attr: Tensor = data.edge_attr  # type: ignore[assignment]
        edges = torch.cat([weight.unsqueeze(-1), attr], dim=-1)
        return layer(h, data.edge_index, edge_type, edges)


class SAGERanker(Ranker):
    """GraphSAGE mean aggregation; ignores edge weights (graph baseline)."""

    def __init__(
        self, in_dim: int, edge_dim: int, hidden: int = 32, layers: int = 2, dropout: float = 0.1
    ) -> None:
        dims = [in_dim] + [hidden] * layers
        super().__init__([SAGEConv(dims[i], hidden) for i in range(layers)], hidden, dropout)

    def layer_forward(self, layer: nn.Module, h: Tensor, data: Data) -> Tensor:
        return layer(h, data.edge_index)


class MLPRanker(Ranker):
    """Same depth and width, no edges: the matched no-graph baseline."""

    def __init__(
        self, in_dim: int, edge_dim: int, hidden: int = 32, layers: int = 2, dropout: float = 0.1
    ) -> None:
        dims = [in_dim] + [hidden] * layers
        super().__init__([nn.Linear(dims[i], hidden) for i in range(layers)], hidden, dropout)


class _SequenceRanker(Ranker):
    """Base of `lstm` and `leadlag`. The model columns are the static features, then
    `channels x seq_bars` sequence columns, channel by channel and newest bar first (the
    lead-lag builder's `<channel>_<k>`). One LSTM runs over every node's sequence; one
    hidden layer scores its last state, the static features and `extra` message columns."""

    def __init__(
        self, in_dim: int, *, seq_bars: int, channels: int, hidden: int, dropout: float, extra: int
    ) -> None:
        if seq_bars < 1 or channels < 1 or seq_bars * channels > in_dim:
            raise ValueError(
                f"need seq_bars >= 1, channels >= 1 and seq_bars x channels <= {in_dim} model "
                "columns"
            )
        n_static = in_dim - seq_bars * channels
        super().__init__([nn.Linear(hidden + extra + n_static, hidden)], hidden, dropout)
        self.n_static, self.seq_bars, self.channels = n_static, seq_bars, channels
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)

    def bars(self, x: Tensor) -> Tensor:
        """[nodes, seq_bars, channels], oldest bar first."""
        seq = x[:, self.n_static :].reshape(-1, self.channels, self.seq_bars)
        return seq.flip(-1).transpose(1, 2)

    def encode(self, x: Tensor) -> Tensor:
        """LSTM state after every bar: [nodes, seq_bars, hidden], oldest first."""
        states, _ = self.lstm(self.bars(x))
        return states

    def score(self, x: Tensor, parts: list[Tensor]) -> Tensor:
        h = torch.cat([*parts, x[:, : self.n_static]], dim=-1)
        return self.head(self.dropout(nn.functional.elu(self.layers[0](h)))).squeeze(-1)


class LSTMRanker(_SequenceRanker):
    """Each node's own sequence and static features, no edges: `leadlag`'s matched
    baseline (same encoder, head and inputs, no leader message)."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        *,
        seq_bars: int,
        channels: int,
        hidden: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            in_dim, seq_bars=seq_bars, channels=channels, hidden=hidden, dropout=dropout, extra=0
        )

    def forward(self, data: Data) -> Tensor:
        x: Tensor = data.x  # type: ignore[assignment]
        return self.score(x, [self.encode(x)[:, -1]])


class Leaders(NamedTuple):
    """The (leader, lag) pairs the followers used, one row per pair."""

    follower: Tensor  # node index
    leader: Tensor  # node index
    edge: Tensor  # column of edge_index
    lag: Tensor  # bars the follower trails the leader by (1 .. lags)
    weight: Tensor  # attention weight over all the follower's pairs; kept ones sum to <= 1


class LeadLagRanker(_SequenceRanker):
    """Learned lead-lag network (Phase 2). Edges are candidates, leader -> follower.

    Lag d (1 .. `lags`) means the follower trails the leader by d bars: its LSTM state now
    should look like the leader's state d bars before t. A pair's score is the cosine
    similarity of the two states in one learned projection, times a learned sharpness
    (starting at 5), plus a learned per-lag bias and a learned term on the edge columns
    (the |pcorr| prior). A true match scores high from the start, so the model does not
    have to learn what similar means.

    Attention weights are a softmax over all of a follower's (candidate, lag) pairs; only
    the `top_k` largest are kept, and they are not rescaled. So a poor pick loses weight
    to the others, which can then replace it. A kept pair's value is what the leader did
    since the matched bar, the sum of its bars k = 0 .. d-1: the move the follower has not
    made yet. The head scores the follower's own state, that message and the static
    features.
    """

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        *,
        seq_bars: int,
        channels: int,
        hidden: int = 32,
        lags: int = 5,
        top_k: int = 3,
        dropout: float = 0.1,
    ) -> None:
        if not 1 <= lags < seq_bars or top_k < 1:
            raise ValueError("need 1 <= lags < seq_bars and top_k >= 1")
        super().__init__(
            in_dim,
            seq_bars=seq_bars,
            channels=channels,
            hidden=hidden,
            dropout=dropout,
            extra=hidden,
        )
        self.lags, self.top_k = lags, top_k
        self.project = nn.Linear(hidden, hidden)
        self.log_sharpness = nn.Parameter(torch.tensor(math.log(5.0)))
        self.lag_bias = nn.Parameter(torch.zeros(lags))
        self.value = nn.Linear(channels, hidden)
        # Starts at zero: a random sign would steer the first picks toward weak or strong
        # candidates, and pairs never picked teach the model little.
        self.prior = nn.Linear(edge_dim, 1, bias=False)
        nn.init.zeros_(self.prior.weight)

    def forward(self, data: Data) -> Tensor:
        x: Tensor = data.x  # type: ignore[assignment]
        states = self.encode(x)
        message, _ = self.attend(data, states)
        return self.score(x, [states[:, -1], message])

    @torch.no_grad()
    def leaders(self, data: Data) -> Leaders:
        """The pairs each follower uses on `data` (call `eval()` first for dropout-free
        scores; the choice itself has no dropout)."""
        return self.attend(data, self.encode(data.x))[1]  # type: ignore[arg-type]

    def match(self, states: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        """[edges, lags]: how much each follower's state now looks like its candidate's
        state d bars before t."""
        z = nn.functional.normalize(self.project(states), dim=-1)
        now, back = z[:, -1], z[:, -1 - self.lags : -1].flip(1)  # [nodes, (lags,) hidden]
        return self.log_sharpness.exp() * (now[dst].unsqueeze(1) * back[src]).sum(-1)

    def attend(self, data: Data, states: Tensor) -> tuple[Tensor, Leaders]:
        x: Tensor = data.x  # type: ignore[assignment]
        edge_index: Tensor = data.edge_index  # type: ignore[assignment]
        weight: Tensor = data.edge_weight  # type: ignore[assignment]
        attr: Tensor = data.edge_attr  # type: ignore[assignment]
        n, hidden = states.shape[0], states.shape[-1]
        src, dst = edge_index
        counts = torch.bincount(dst, minlength=n)
        width = int(counts.max()) if dst.numel() else 0
        if width == 0:  # no follower has a candidate
            none = dst.new_zeros(0)
            return states.new_zeros(n, hidden), Leaders(none, none, none, none, states.new_zeros(0))

        # Index d - 1 along the lag axis is lag d.
        since = self.bars(x).flip(1)[:, : self.lags].cumsum(1)  # [nodes, lags, channels]
        prior = self.prior(torch.cat([weight.unsqueeze(-1), attr], dim=-1))  # [edges, 1]
        scores = self.match(states, src, dst) + self.lag_bias + prior  # [edges, lags]

        # Each follower's pairs side by side (empty slots -inf, weight 0), softmax over all
        # of them, keep the top_k.
        order = torch.argsort(dst, stable=True)
        start = (counts.cumsum(0) - counts)[dst[order]]
        slot = torch.arange(len(order), device=dst.device) - start
        grid = scores.new_full((n, width, self.lags), float("-inf"))
        grid[dst[order], slot] = scores[order]
        edge_at = torch.full((n, width), -1, dtype=torch.long, device=dst.device)
        edge_at[dst[order], slot] = order
        flat = grid.reshape(n, -1)
        has = torch.isfinite(flat).any(1, keepdim=True)  # followers with a candidate
        probs = torch.softmax(flat.masked_fill(~has, 0.0), dim=1) * has
        top, pick = probs.topk(min(self.top_k, width * self.lags), dim=1)
        kept = top > 0
        attn = top * kept
        edge, lag = edge_at.gather(1, pick // self.lags), pick % self.lags
        leader = src[edge.clamp(min=0)]
        message = (attn.unsqueeze(-1) * self.value(since[leader, lag])).sum(1)
        rows = kept.nonzero(as_tuple=True)
        return message, Leaders(rows[0], leader[rows], edge[rows], lag[rows] + 1, attn[rows])


MODELS: dict[str, Callable[..., Ranker]] = {
    "gatv2": GATv2Ranker,
    "rgatv2": RelationalGATv2Ranker,
    "graphsage": SAGERanker,
    "mlp": MLPRanker,
    "lstm": LSTMRanker,
    "leadlag": LeadLagRanker,
}


def build_model(spec: dict, sample: Data) -> Ranker:
    """Instantiate `spec["name"]` with the other keys as arguments, sized from one sample.
    `train` holds the model's training overrides (`gnns.train.run.train_settings`), not
    model arguments."""
    if spec["name"] not in MODELS:
        raise ValueError(f"unknown model {spec['name']!r}; valid: {sorted(MODELS)}")
    params = {k: v for k, v in spec.items() if k not in ("name", "train")}
    x: Tensor = sample.x  # type: ignore[assignment]
    attr: Tensor = sample.edge_attr  # type: ignore[assignment]
    return MODELS[spec["name"]](x.shape[1], 1 + attr.shape[1], **params)
