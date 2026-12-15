"""Trainer: fit one model on one fold's training samples, early-stopping on validation IC."""

import copy
import math

import polars as pl
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from gnns.eval.metrics import daily_ic, ic_summary


def train_fold(
    model: nn.Module, train: list[Data], val: list[Data], cfg: dict, loss_fn, device: str
) -> tuple[nn.Module, list[dict]]:
    """AdamW for up to `max_epochs`; stop after `patience` epochs without a better mean
    validation IC and restore the best weights. Returns (model, per-epoch history).

    `val_ic` is against the training target, which picks the epoch; `val_ic_return` is
    against the forward return (the same number unless the graph has a `target:` block).

    `weight_decay` (default 0) is decoupled from the gradient step; at 0, AdamW is exactly
    Adam."""
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0)
    )
    loader = DataLoader(
        train,  # type: ignore[arg-type]
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    best_ic, best_state, wait, history = -math.inf, copy.deepcopy(model.state_dict()), 0, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        total = 0.0
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss = loss_fn(model(batch), batch.y, batch.label_mask, batch.batch)
            loss.backward()
            opt.step()
            total += loss.item() * batch.num_graphs
        scored = predict(model, val, device)
        val_ic = ic_summary(daily_ic(scored, against="target"))["mean_ic"]
        val_ic_return = ic_summary(daily_ic(scored))["mean_ic"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(train),
                "val_ic": val_ic,
                "val_ic_return": val_ic_return,
            }
        )
        if val_ic > best_ic:
            best_ic, best_state, wait = val_ic, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model: nn.Module, samples: list[Data], device: str) -> pl.DataFrame:
    """(timestamp, ticker, score, fwd_return, target) for every ranked (target) node at
    every date whose label window is complete; `fwd_return` (the forward return) and
    `target` (what the model was trained on, the same unless the graph has a `target:`
    block) are null where a node has no label.

    Dates in the last `horizon_bars + 1` bars (no labels yet) give no rows, so a consumer
    never sees a null return there. Metrics drop null returns; the backtest raises if it
    holds one (docs/CONTRACTS.md, "Labels").
    """
    model.eval()
    frames = []
    for d in samples:
        if not d["labeled"]:
            continue
        d = d.to(device)
        keep = d["target_mask"].cpu().numpy()
        labeled = d["label_mask"].cpu().numpy()[keep]
        y = d["y"].cpu().numpy()[keep]
        ret = d["ret"].cpu().numpy()[keep] if "ret" in d else y
        scores = model(d).cpu().numpy()
        frames.append(
            pl.DataFrame(
                {
                    "timestamp": [d["timestamp"]] * int(keep.sum()),
                    "ticker": [t for t, m in zip(d["node_ids"], keep, strict=True) if m],
                    "score": scores[keep],
                    "fwd_return": [
                        float(v) if ok else None for v, ok in zip(ret, labeled, strict=True)
                    ],
                    "target": [float(v) if ok else None for v, ok in zip(y, labeled, strict=True)],
                },
                schema_overrides={
                    "ticker": pl.String,
                    "score": pl.Float32,
                    "fwd_return": pl.Float32,
                    "target": pl.Float32,
                },
            )
        )
    if not frames:
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime("us", "America/New_York"),
                "ticker": pl.String,
                "score": pl.Float32,
                "fwd_return": pl.Float32,
                "target": pl.Float32,
            }
        )
    return pl.concat(frames)
