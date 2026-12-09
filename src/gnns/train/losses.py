"""LossFactory: config name -> ranking loss over each snapshot's masked nodes."""

import math
from collections.abc import Callable

import torch


def listmle(
    scores: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, batch: torch.Tensor
) -> torch.Tensor:
    """ListMLE per snapshot: -log P(true order of y | scores), averaged per position, then
    over snapshots. Only `mask` nodes count; snapshots in a batch never mix."""
    losses = []
    for g in torch.unique(batch[mask]):
        sel = mask & (batch == g)
        s = scores[sel][torch.argsort(y[sel], descending=True, stable=True)]
        if len(s) >= 2:
            losses.append((torch.logcumsumexp(s.flip(0), 0).flip(0) - s).mean())
    return torch.stack(losses).mean() if losses else scores.sum() * 0


def listmle_no_info(n: int) -> float:
    """ListMLE when every score is equal: log(n!) / n, the loss of pure guessing. Any model
    whose scores ignore the returns averages at least this."""
    return math.lgamma(n + 1) / n


TOP_K = 10  # listmle_top10: the backtest's names held on a 96-stock universe


def listmle_top10(
    scores: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, batch: torch.Tensor
) -> torch.Tensor:
    """Top-k ListMLE (Xia, Liu and Li 2009): -log P(the true top k, in order, come first),
    averaged over those k positions, then over snapshots. Only the order of the k best
    returns counts, which is what a long-only top-k portfolio needs; the rest enter only
    as the names each of the k must beat. Equals `listmle` when a snapshot has <= k nodes."""
    losses = []
    for g in torch.unique(batch[mask]):
        sel = mask & (batch == g)
        s = scores[sel][torch.argsort(y[sel], descending=True, stable=True)]
        if len(s) >= 2:
            losses.append((torch.logcumsumexp(s.flip(0), 0).flip(0) - s)[:TOP_K].mean())
    return torch.stack(losses).mean() if losses else scores.sum() * 0


def listmle_top10_no_info(n: int) -> float:
    """Top-k ListMLE at equal scores: the mean of log(n), log(n - 1), ..., log(n - k + 1)."""
    k = min(TOP_K, n)
    return (math.lgamma(n + 1) - math.lgamma(n - k + 1)) / k


def ic(
    scores: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, batch: torch.Tensor
) -> torch.Tensor:
    """Minus the Pearson correlation of the scores with the ranks of y, per snapshot, averaged
    over snapshots: trains on the rank IC the runs are scored on (a Pearson IC of the scores
    against ranked returns). Ties in y are broken by order, which float returns rarely need."""
    losses = []
    for g in torch.unique(batch[mask]):
        sel = mask & (batch == g)
        if int(sel.sum()) < 3:
            continue
        s = scores[sel] - scores[sel].mean()
        r = torch.argsort(torch.argsort(y[sel])).to(s.dtype)
        r = r - r.mean()
        losses.append(-(s * r).sum() / ((s.norm() + 1e-6) * r.norm()))
    return torch.stack(losses).mean() if losses else scores.sum() * 0


LOSSES: dict[str, Callable[..., torch.Tensor]] = {
    "listmle": listmle,
    "listmle_top10": listmle_top10,
    "ic": ic,
}
# Per loss: its value at equal scores for a snapshot of n labelled nodes (a chart reference).
NO_INFO: dict[str, Callable[[int], float]] = {
    "listmle": listmle_no_info,
    "listmle_top10": listmle_top10_no_info,
    "ic": lambda n: 0.0,
}


def no_info_loss(name: str, samples: list) -> float:
    """Average no-information loss over snapshots, as the training loss averages them."""
    counts = [int(d["label_mask"].sum()) for d in samples]
    values = [NO_INFO[name](n) for n in counts if n >= 2]
    return sum(values) / len(values) if values else math.nan
