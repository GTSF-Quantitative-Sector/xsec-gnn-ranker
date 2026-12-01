# gnns.train

WalkForwardSplitter (date-based folds with label purging), GraphSnapshotDataset
(PyG-compatible batching), ModelFactory and LossFactory registries, and the Trainer
loop. This layer reads machine settings.

## WalkForwardSplitter decisions

- `walk_forward(axis, cfg["walk_forward"], cfg["horizon_bars"]) -> list[Fold]`; a `Fold`
  is six inclusive timestamps (train, val, test start/end) plus `holdout`. Bar positions
  only; it never sees snapshots or labels. Pass the bar axis from the first snapshot onward.
- Layout: train | gap | val | gap | test, gap = `horizon_bars + 1`, so every
  label ends before the next period starts. Test periods tile in steps of `test_bars`,
  anchored so one starts exactly at the required `holdout_start`; folds testing from it on
  are `holdout=True`. The last may be partial. `rolling` or `expanding` training window;
  bars before the first fold's training window are unused in both.
- Training and tuning code must skip `holdout=True` folds unless a run is explicitly the
  final held-out evaluation.
- Validation is for early stopping and tuning only (`docs/RESEARCH_PROTOCOL.md`).

## Run and sweep decisions

- `run.py` is split along its seams: `build(cfg) -> Built` (snapshots, labels, search
  folds, per-fold datasets, manifests), `train(built, role, cfg, device) -> Trained` (one
  model, `model` or `baseline`, on every fold; keeps each fold's best-epoch model on CPU),
  `importance`, `summarize(results, cfg, test=)` and `log_run(..., predictions=,
  parent_run_id=)`. `run()` (`gnns train`) calls them for both models.
- Training settings per model = config.yaml `train:` with the graph file's
  `<role>.train:` on top (`train_settings`). `seed` is shared and rejected there;
  `build_model` ignores the `train` key.
- `sweep.py` (`gnns sweep`, issue #9): stage 1 trains only the GNN on every `model_grid`
  combination x seed, building once per distinct data-side (§2) setting; stage 2 trains
  only the baseline on every `baseline_grid` combination x seed on the stage-1 winner's
  `Built` (no rebuild). Winner = highest mean `val_ic` over seeds, ties to the earlier
  combination in grid order (`better`). Epochs with a NaN validation IC are never kept
  (`fold_val_ic`), a NaN combination never wins, and a stage where every combination is
  NaN stops the sweep. Allowed keys per grid: the table in
  `docs/RESEARCH_PROTOCOL.md`, "Settings: tuned vs fixed" (`check_key`).
- Keep-best-so-far holds the winner's `Trained` per seed (predictions and models), so the
  final runs (one per seed, both winners) need no retraining; permutation importance is
  computed only there, from the kept models. Stage runs log validation metrics only.
- `features.min_history_bars` is set for every combination to the largest any
  `model_grid` combination needs (`required_history`, never below the file value), so all
  are scored on the same folds and node sets. `required_history` reads a builder's
  `lookbacks()` by constructing it on empty inputs, so builders must not touch data in
  `__init__` (both current builders only store and validate params).
- Only the main process writes MLflow; jobs run one after another (parallelism: #17).

## Dataset decisions

- `dataset.build_dataset(snapshots, labels, start, end, cfg) -> list[Data]` for one
  period (e.g. a fold's train range). One sample = one snapshot (a whole cross-section at
  one `t`), as a PyG `Data` with `x`, `edge_index`, `edge_weight`, `edge_attr`, `y`,
  `label_mask`, plus `node_ids` and `timestamp`. `label_mask` = ranked (`target_mask`) and
  has a label. Batch with `torch_geometric.loader.DataLoader`; graphs stay disjoint.
- Each sample also carries the snapshot's `edge_type` (one relation per edge), which only
  relation-aware models read: `rgatv2` runs a GATv2 attention per relation over that
  relation's edges and sums them with a linear transform of the node itself (R-GCN-style),
  so self loops are counted once. It raises on an edge type >= its `relations`. Planted
  test: labels from positive neighbors minus negative ones, all edges weighted 1;
  `rgatv2` learns it and beats `gatv2`, which sees only the weights.
- Model node columns = the construction's `features.list` columns plus builder-added
  columns listed in its graph file's `extra_model_features` (default `[]`); edge columns
  only those in `model_edge_attrs` (default `[]`).
- `y` is the raw forward return (`gnns.data.labels`); losses that need ranks rank inside
  the loss.
- Losses (`losses.py`): `listmle` (default); `listmle_top10`, top-k ListMLE with k = 10
  (Xia, Liu and Li 2009: only the true top 10's order counts, the rest only as names to
  beat), aimed at the long-only top-k portfolio; `ic`, minus the Pearson correlation of
  the scores with the ranks of y per snapshot, aimed at rank IC (snapshots with fewer
  than 3 labelled nodes are skipped). On 96 large caps (`docs/experiments/stock_check.md`)
  both moved the `mlp` from about -0.010 to +0.012 to +0.015 test IC, on 2 seeds.
- Nodes without a label stay in the graph (they still pass messages) and are excluded
  from the loss and IC via `label_mask`: whether a label exists depends on bars after `t`.
- Normalizes those features cross-sectionally at each `t`, per node type, using one
  shared function (`dataset.normalize`, so analysis can reproduce what the model saw).
  Config `normalize: rank | zscore | none` in `config/config.yaml`, set to `rank` (percentile scaled to [-1, 1], ties
  averaged, a lone node gets 0); `zscore` is clipped at ±3.
- Columns the builder marked `feature_prescaled` skip that scaling and reach the model as
  the builder computed them; the rest of the snapshot is still scaled with `normalize`.
  The model and the baseline see the same values, because both go through `to_data`.
- Single-node types and values shared by every node at `t` can't be normalized
  cross-sectionally (rank makes them 0). The builder scales them itself, as time-series
  scaling from data known by `t`, and marks them `feature_prescaled`.

## Sequence models (`lstm`, `leadlag`)

- Model columns are the static features, then `channels x seq_bars` sequence columns,
  channel by channel, newest bar first (the `lead_lag` builder's `<channel>_<k>`). The
  model spec repeats `seq_bars` and the channel count; the builder's `check_config`
  checks them. One LSTM reads every node's bars; one hidden layer scores its last state,
  the static features and, for `leadlag`, the leader message. `lstm` is `leadlag` without
  the message: the matched baseline for lead-lag lift.
- `leadlag` (Phase 2), lag d = 1 .. `lags`: the follower trails the leader by d bars.
  Score of (candidate, d): cosine similarity of the follower's state now and the
  candidate's state d bars before `t`, in one learned projection, times a learned
  sharpness (starts at 5), plus a learned per-lag bias and a learned term on the edge
  columns (starts at zero). Softmax over all of a follower's pairs, keep the `top_k`, no
  rescaling: rescaled weights sum to 1 whatever the scores, so lowering every kept pair
  together changes nothing and poor picks can stay kept. Value: the candidate's bars
  `k = 0 .. d-1` summed, the move the follower has not made yet. `leaders(data)` returns
  the kept pairs for analysis.
- These choices come from the planted test (`tests/train/test_planted_lead_lag.py`, best
  possible IC 0.51):
  - Value taken at the key's own lag (the matched bar, which the follower has already
    repeated): IC 0.21, the right pair 24% of the time.
  - With a weight of 1 on the true leader's edge and 0 on the others, a hint the model
    only has to learn to trust: rescaled top-k weights and a randomly signed prior found
    the true leader 2% of the time. Unrescaled weights and a prior starting at zero: still
    0%, because a plain distance between states starts with nearly equal weights (about
    0.12 on each of 9 pairs) and the hint never took hold.
  - Cosine similarity with a learned sharpness: IC 0.33 and the right pair 85% of the
    time (plain distance: 0.31 and 70%); with the hint, 0.42 and 100%.
  - Across torch seeds 0 to 4: IC 0.30 to 0.34 and the right pair 76 to 85% of the time.
    With the hint, IC 0.42 to 0.46 and the right leader always, but in 3 of 5 seeds at
    lags 1 and 3 together instead of lag 2: with `top_k` > 1 a lag can be split between
    its neighbors, so read `leaders()` lags as approximate (or use `top_k: 1`) when
    analysing which lags a trained model uses.
