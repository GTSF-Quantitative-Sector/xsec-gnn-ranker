# xsec-gnn-ranker

Cross-sectional GNN stock ranker (GTSF Quant Sector). Research plan:
[docs/project_overview.md](docs/project_overview.md) (✓ marks finished steps). In progress
and next: the repo's [Issues](https://github.com/GTSF-Quantitative-Sector/xsec-gnn-ranker/issues).

## Setup

    conda env create -f environment.yml
    conda activate gnns

After pulling a change to `environment.yml`, run `conda env update -f environment.yml --prune`.

Once per clone, turn on the repo's git hooks (worktrees and slots share the setting):

    git config core.hooksPath .githooks

Install the GitHub CLI ([cli.github.com](https://cli.github.com)) and log in once:
`gh auth login`. The issue check, its hooks and `slot.py sync` use it.

Always run the pipeline from an activated `gnns` env: torch, cuDNN and MKL find their
libraries through the env's `PATH`. `conda` installs the CUDA build of pytorch when it finds
an NVIDIA driver, and the CPU build otherwise.

**Windows, once per machine, before creating the env:**

- Enable long paths (pytorch's package has paths over 260 characters), in an
  administrator PowerShell:

      New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force

- If `conda config --show channels` lists `repo.anaconda.com` URLs, run
  `conda config --set channel_priority strict`. Otherwise conda can install Anaconda's
  pytorch next to conda-forge's cuDNN, and torch fails with "Cannot load symbol
  cudnnGetVersion".

Create `.env` at the repo root (gitignored) with your Massive API key:

    MASSIVE_API_KEY=your_key_here

Per-machine settings go in `config/machine.yaml` (gitignored, optional):

    data_root: data   # where datasets are written (default: data/)
    graph: sector_etf_corr   # optional: try a construction locally (team default: config.yaml)

Any top-level key in `machine.yaml` (e.g. `graph:`, `normalize:`) overrides the shared
value in `config/config.yaml`. The override replaces the key whole: nested blocks such as
`train:` are not merged, so copy the full block to change one of its values.

### WRDS access

The S&P 500 universe (issue #1) uses Wharton Research Data Services (WRDS), read over its
PostgreSQL interface with `psycopg2` (in `environment.yml`; after pulling, run
`conda env update -f environment.yml --prune`).

1. Add your WRDS login to `.env`:

       WRDS_USERNAME=your_wrds_username
       WRDS_PASSWORD=your_wrds_password

   If `WRDS_PASSWORD` is not set, the password is read from a standard pgpass file instead
   (`%APPDATA%\postgresql\pgpass.conf` on Windows, `~/.pgpass` elsewhere).

2. Check the connection and what the subscription can read (approve the Duo push on your
   phone if one arrives; the connection waits for it):

       python scripts/wrds_probe.py                                # all sections
       python scripts/wrds_probe.py --sections datastream indexes  # skip the slow general one

   The probe prints metadata and aggregates only, and saves them to
   `<data_root>/wrds_probe/` (delete the folder when done).

3. Fetch the extracts the `sp500` universe is built from (one connection, about 30 s;
   approve the Duo push):

       gnns fetch-wrds

   This writes `<data_root>/wrds/<extract>/` (Datastream's S&P 500 lists, ticker, CUSIP and
   name history; CRSP's security history of every share class of those companies,
   distributions, delistings, and daily prices, returns and market caps, from the warm-up
   before `data.start` on; see "Build price datasets" below). Run it again to refresh: Datastream updates monthly, CRSP annually.
   `gnns build-universe` and `gnns build-data` only read these files and never connect to
   WRDS.

   Every connection attempt sends a Duo push. If it isn't approved within the 2-minute
   wait, the login fails with `timeout expired` or `PAM authentication failed`, and Duo
   locks the account after several unanswered pushes in a row. So don't rerun the command
   in a loop: check your phone, then try once more.

### CI

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`,
`pyright` and `pytest` on Ubuntu for every push to `main` and every pull request, in an
env built from `environment.yml`. Results are on the repo's Actions tab and on each pull
request. Run the same four commands locally before pushing.
On pull requests a second job, `issues`, runs the issue check below.

Merge pull requests with **Merge when ready** (the merge queue). GitHub then reruns both
jobs on the latest `main` plus the PR and merges only if they pass, so the issue check
sees the issues as they are at merge time, not as they were at the PR's last push. A
merge takes a few minutes.

### Workflow

GitHub Issues are the to-do list, and agents follow the rules in `CLAUDE.md` ("Workflow").

1. **Start:** open an issue with an area label (infra, data, graphs, train, eval,
   backtest) and a Goal, Done when and Steps checklist, then
   `python scripts/slot.py start <slot> <N>-<slug>` and start a session there.
2. **Work:** the agent ticks steps as it goes. When it needs another workstream's work,
   it opens a sub-issue there, marks its own issue blocked, and stops once only blocked
   work is left.
3. **Finish:** the agent pushes the branch and opens a PR saying `Closes #<N>` (plus
   `Closes #<sub-issue>` for each handoff it resolved). CI runs `check` and `issues`.
4. **Merge:** **Merge when ready** (below), then `python scripts/slot.py sync`, and resume
   the threads it lists as "resume".

### Issue check

`scripts/issue_check.py` checks the GitHub issue of the current branch (`<N>-<slug>` works
on issue #N) and lists what still blocks its pull request. It needs `gh`, logged in
(`gh auth login`). Branches named `research/<slug>` skip it (research write-ups, merged
by hand); in CI, any other branch without an issue number fails it.

    python scripts/issue_check.py check        # what still blocks this branch's PR
    python scripts/issue_check.py check --ci   # same, but exit 1 if anything does (CI)
    python scripts/issue_check.py session      # the issue, its handoffs and blockers, the check

Claude Code runs `session` at the start of every session (`.claude/settings.json`), so each
agent starts with its workstream's issue, open handoffs and blockers in context.
After each commit, the `post-commit` git hook runs `check` and prints its findings (it never
blocks the commit).

### Working on several branches at once (slots)

The repo folder (home) stays on `main`. Parallel tasks run in **slots**: reusable git
worktrees next to it (`<repo>-slot1`, `-slot2`, …), each with its own conda env
(`gnns-slot1`, …) and the package installed from that folder, so a slot always runs its
own code. Slots share the home repo's `data/` (via their `machine.yaml`) and copy its `.env`.
MLflow runs stay per slot. From the home repo, with conda available:

    python scripts/slot.py setup 1 2 3          # once: worktree + env clone (~2 min each)
    python scripts/slot.py start 1 2-backtester # branch <N>-<slug> from local main (seconds)
    python scripts/slot.py list                 # slots, branches, uncommitted work
    python scripts/slot.py sync                 # after a merge: update main, free slots
    python scripts/slot.py remove 1             # delete a slot's worktree and env

`setup` copies every line of the home `config/machine.yaml` except `data_root` into the new
slot, so a local override there (e.g. `graph:`) carries into every slot set up afterwards.
Edit a slot's own `config/machine.yaml` to change it there.

`start` refuses if the slot has uncommitted work, reuses the branch if it already exists,
and updates the slot's env only when `environment.yml` changed. Pull `main` in the home
repo first. Then start the session from a prompt with the slot's env active (`conda
activate gnns-slot1`, `cd` into the slot, `claude`); if you use VS Code, close it first so
the new window picks up the slot's env. Finish a task by pushing its branch and opening a
pull request.

After merging a pull request, run `sync` (needs `gh`). It pulls `main` in the home repo,
deletes each branch whose PR merged, including one the PR moved past (e.g. updated on
GitHub), and detaches its slot at `main` (it keeps a branch with commits the PR doesn't
have, or a slot with uncommitted changes), then lists each slot's thread:
blocked on an open issue, resume (a blocker's fix is on `main` but not yet in the branch:
rebase, then read the blocker's Resolution), or working.

## Usage

Every stage runs through the `gnns` command and reads `config/config.yaml`. To change what a
stage does, edit config, not code.

### Build price datasets

1. Choose universes, or add one as `config/universes/<name>.yaml`:

       kind: list
       tickers: [XLB, XLC, XLE]

   Keep benchmark tickers in the `benchmarks` universe, never in a construction's list: every
   ticker in a universe becomes a ranked graph node. `sp500`
   ([config/universes/sp500.yaml](config/universes/sp500.yaml)) is the central equity universe:
   S&P 500 members point in time (see "The sp500 universe" below). It needs
   `gnns fetch-wrds` (WRDS access, above) and `gnns build-universe` first.
2. Set the `data` block in `config/config.yaml`:

       data:
         universes:
           - sp500
           - sector_etfs
           - benchmarks
         bar: 1d            # shared by every universe; only 1d is supported so far
         start: 2010-01-01  # first evaluated date (first snapshot)
         end: 2025-12-31    # inclusive; at most CRSP's last date while sp500 is built

3. Run `gnns build-data` (for `sp500`, after `gnns build-universe`).

Every dataset starts a **warm-up** before `data.start`, so features and adv windows are
complete on the first evaluated date. The warm-up is the longest lookback any
construction or universe needs: the largest `features.min_history_bars` across
`config/graphs/*.yaml`, and the sp500 `adv_windows`. Today that is 252 bars, so the data
starts on 2008-12-19 (1.5 calendar days per bar, to cover weekends and holidays).
Snapshots and folds start at `data.start`. If you raise a graph's `min_history_bars`
beyond the warm-up, `gnns build-graphs` says so: rerun `gnns fetch-wrds`,
`gnns build-universe` and `gnns build-data`.

This writes `<data_root>/<universe>/<bar>/prices.parquet` and `manifest.json` for each
universe (schema in [docs/CONTRACTS.md](docs/CONTRACTS.md)). Prices are adjusted for splits
and dividends as of the build date, so every build re-downloads the full range. All universes
are validated before any is written; if one fails, the build stops with a list of problems
and leaves every existing dataset untouched.

`gnns build-data` also builds the extra datasets of the **selected** construction (`graph:`,
after `config/machine.yaml` overrides): the `sources:` entries in its graph file that name a
`kind`, over the same date range, into `<data_root>/<path>/`. Other constructions' datasets
are not built. For `macro_sensitivity`, that is `<data_root>/macro/` (Massive series listed
in its graph file; see [docs/graphs/macro_sensitivity.md](docs/graphs/macro_sensitivity.md)).
They are validated together with the universes, so a failure in either writes nothing. The
construction's `universe` must be one of `data.universes`. For the macro dataset the
command also prints, per factor, the bars of that universe where the factor has no bar of
its own and its last value is carried forward (e.g. `macro oil: 27 bars carried forward
...`); the full list is `carried_forward` in `<data_root>/macro/manifest.json`, which every
run logs as `manifest_macro.json`.

#### The sp500 universe

Three commands, each run once and stored (rerun only to change the data), then a check:

    gnns fetch-wrds       # WRDS extracts -> <data_root>/wrds/ (about 30 s, one Duo approval)
    gnns build-universe   # universe table, raw bars, delistings (about 1 min, Massive)
    gnns build-data       # adjusted prices, plus the other universes (seconds for sp500)
    gnns check-data       # every data check -> <data_root>/sp500/checks.csv (see below)

`gnns build-universe` builds the **universe table**, `<data_root>/sp500/universe/`: one row
per security per session it trades, for every security on Datastream's month-end S&P 500
lists in the date range (every share class). `member` marks the sessions it is in the
index; the other rows are there for feature lookbacks and labels. Each row carries the
security's identifiers on that date (`security_id` = Datastream infocode; Massive,
Datastream and CRSP tickers; CUSIP, ISIN, company, PERMNO, PERMCO), the list in force
(`list_date`), `dollar_volume` (Massive VWAP × volume), its trailing means `adv_20` and
`adv_63` (windows in [config/universes/sp500.yaml](config/universes/sp500.yaml)), and
`mktcap` (CRSP, summed over the company's share classes). Read it with
`gnns.data.universe.load(root, "sp500")`. It also writes:

- `<data_root>/sp500/raw_bars/`: Massive's unadjusted daily OHLCV and VWAP of every
  security, fetched by the ticker it had on each date, ending at a delisted security's last
  CRSP trading day;
- `<data_root>/sp500/delistings/`: each delisted security's final value, as a return from
  its last Massive close (CRSP's last price × (1 + CRSP's delisting return)).

`gnns build-data` then adjusts the raw bars with CRSP's factor on every CRSP distribution
date (dividends, splits, spinoffs alike, and a CRSP record switch in a reorganization) into
`<data_root>/sp500/1d/`. The data ends at CRSP's last date (2025-12-31 now): both commands
refuse a later `data.end`.

A construction's nodes are the members; its graph file narrows them with
`universe_filters`, applied in order (`gnns.data.restrict`):

    universe: sp500
    universe_filters:
      - one_class_per_company: {by: adv_63}   # most liquid class, decided at each list
      - top_n: {by: mktcap, n: 100}           # any column: adv_20, adv_63, mktcap, ...

Rules: [docs/CONTRACTS.md](docs/CONTRACTS.md), "Membership universes" and "Identifiers".
`gnns build-universe` fails, listing the securities, only if the identifiers break an
invariant (a ticker shared by two securities on a date).

### Check the built data

After each raw build (`gnns build-universe` and `gnns build-data`), run

    gnns check-data

It runs every data check (member sessions without a bar, PERMNO or market cap; CRSP record
switches; delisting gaps; Massive opens and closes against CRSP's within 0.1%; adjustments
against CRSP's returns; ...), prints one table of open and accepted issues per check plus how often
daily returns match CRSP's, and writes the open issues to `<data_root>/sp500/checks.csv`
(`check, security_id, first, last, detail`). The checks are listed in
[docs/CONTRACTS.md](docs/CONTRACTS.md), "Data checks".

Each issue ends in one reviewed row in a tracked file:

- **a fix,** in [config/universes/overrides.csv](config/universes/overrides.csv)
  (`security_id, id_type, value, valid_from, valid_to, note`): a row replaces derived
  identifiers on the dates it covers (an empty `value` removes them); e.g. a
  `ticker_massive` row for a ticker Datastream's history misses, whose bars the build then
  fetches. A `switch_ratio` row sets a reorganization's share terms. Rerun the builds and
  `gnns check-data`.
- **accepted as is,** in [config/universes/accepted.csv](config/universes/accepted.csv)
  (`check, security_id, first, last, note`): the issue's own row from `checks.csv` with a
  note saying what was found and why nothing changes. It changes nothing in the build and
  drops that one issue from later runs.

In Claude Code, ask for the `data-issues` skill: an agent researches each open issue and
proposes rows, with evidence, for you to review. To look at a security by hand, print what
Datastream and Massive say about it:

    python scripts/override_evidence.py 39979 --symbols JAVA --start 2010-01-01 --end 2010-02-15

Every dataset, including a construction's extra sources, is a folder with its data file and
one `manifest.json` (source, file, rows, sha256, build time, git SHA). **Datasets built
before the manifest gained `source` and `file` must be rebuilt once:** run `gnns build-data`
again; the error names the folder if you haven't.

To use a dataset in code: `gnns.data.store.load(root, universe, bar, start, end)` returns a
polars `LazyFrame` of prices; `gnns.data.store.open(folder)` returns any dataset's
`(LazyFrame, manifest)`.

### Build graph snapshots

Needs the construction's universe built first (`gnns build-data`, after `gnns
build-universe` for `sp500`), plus any extra datasets its doc lists (built by the same
command while the construction is selected).

Available constructions:

| `graph:` | What it is | Doc |
| :-- | :-- | :-- |
| `sector_etf_corr` | 11 sector ETFs, edges = rolling return correlation; exercises the pipeline | [docs/graphs/sector_etf_corr.md](docs/graphs/sector_etf_corr.md) |
| `sp500_mlp` | S&P 500 stocks with no edges: an MLP on price, size, liquidity and risk features against a linear ranker, as a stand-alone top-25 strategy | [docs/graphs/sp500_mlp.md](docs/graphs/sp500_mlp.md) |
| `macro_sensitivity` | sector ETFs + 5 macro nodes (rates, credit, VIX, oil, gold), edges = rolling ridge betas; its macro dataset is built by `gnns build-data` while selected | [docs/graphs/macro_sensitivity.md](docs/graphs/macro_sensitivity.md) |

1. The team default construction is `graph: <name>` in `config/config.yaml`. To try another
   one locally, put `graph: <name>` in `config/machine.yaml` (see Setup). Everything
   specific to a construction lives in `config/graphs/<name>.yaml`: builder, universe,
   `params`, its own node `features`, and `sources` (extra datasets, if any):

       builder: sector_etf_correlation
       universe: sector_etfs
       params:
         window_bars: 60
       features:
         min_history_bars: 60      # a node needs this many bars before it is used
         list:
           - {name: momentum, bars: 20}
           - {name: momentum, bars: 60}
           - {name: volatility, bars: 20}

   Price features (windows in bars): `momentum` (optional `skip`: `{name: momentum, bars:
   252, skip: 21}` is 12-month momentum without the last month), `volatility`,
   `high_distance` (close against the window's highest close), `max_return` (the window's
   largest 1-bar return), and the technical indicators `bollinger_position`,
   `bollinger_width`, `vwap_distance`, `chaikin_flow` (each with `bars`), `macd_histogram`
   (`{fast: 12, slow: 26, signal: 9}`) and `ma_ratio` (`{fast: 20, slow: 50}`).

2. Settings shared by every construction stay in `config/config.yaml`, e.g.
   `horizon_bars: 5`: each label is the return over the next 5 bars, and there is one
   snapshot (and one rebalance) every 5 bars, ≈ weekly on daily data.

3. Run `gnns build-graphs`. It builds every snapshot in memory and prints a summary
   (count, date range, node and edge counts, and the walk-forward folds with the held-out
   ones marked); nothing is written to disk.

`min_history_bars` must cover the builder's price window (e.g. `window_bars`); the command
stops with an error otherwise. A builder can also reject settings it can't work with; that
check runs before any data is loaded.

A date where the builder returns no target node (e.g. its own inputs aren't available yet)
is dropped, and the command logs how many were dropped and the first and last such date.
If every date is dropped it stops with an error.

### Train, evaluate and plot

Needs the construction's universe and the `benchmarks` universe built (`gnns build-data`).

1. In the construction's graph file, set the `model` (`gatv2`, `graphsage`, `mlp` or
   `linear`) and its matched no-graph `baseline` (normally `mlp`; `linear` when the model is
   itself an `mlp`), plus `extra_model_features` and `model_edge_attrs` if a builder adds
   columns the model should see. An `mlp`'s `hidden` is one width repeated `layers` times, or
   a list with one width per hidden layer (`hidden: [16, 8]`, without `layers`). `linear`
   takes no arguments. Both models train on the forward return, or, with a `target:` block,
   on its rank net of some snapshot columns at each date (`target: {neutralize:
   [volatility_63]}`: what volatility doesn't explain). Early stopping uses that target;
   test metrics and backtests always use the forward return.
2. Shared settings in `config/config.yaml`: `train` (loss, learning rate, weight decay,
   batch size, epochs, early-stopping patience, seed), `eval` (quantiles, permutation
   repeats, rolling-IC window, `gnns evaluate`'s `factors` and `split_year`), `backtest` (see
   "Backtest") and `normalize`. A graph file may hold its own `eval:` and `backtest:` blocks,
   whose keys replace these one by one (also over `config/machine.yaml`). `train` holds the
   defaults for both models; either model can override any of them except `seed` under
   its own `train:` in the graph file:

       model:
         name: gatv2
         hidden: 32
         train: {lr: 0.003}     # the GNN only; the baseline keeps config.yaml's lr
3. Run `gnns train`. It trains the model and the baseline on every search fold (held-out
   folds are never touched), stopping early on validation rank IC, scores each fold's
   test period, and logs an MLflow run: resolved config, git SHA, the manifest of each
   dataset it read (`manifest_prices.json`, plus one per extra source, as read at the start),
   test IC metrics, validation IC (`<model>_val_ic`, the column to compare runs on, and
   `<model>_fold_val_ic` per fold),
   training histories and predictions. It then backtests the run (see "Backtest") and
   makes its charts (step 5), and prints the run id with a backtest summary.
4. Browse runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db` (open
   http://127.0.0.1:5000). Runs live in the gitignored `mlflow.db` and `mlruns/`.
5. Charts: `gnns train` makes them for its run. To remake them for any run (e.g. one
   trained before a chart existed), run `gnns report <run_id>`. It works from that run's
   saved predictions (no retraining, a few seconds) and attaches the charts to the run:
   rank IC over time, cumulative IC, IC by fold (model vs baseline), quantile cascade,
   quantile equity curves, score spread, permutation importance per
   input and for edges (`eval.permutation_repeats`), per-fold training curves with the
   no-information loss line, and the feature correlation matrix (search period).

### Sweep (grid search)

Needs what `gnns train` needs. `gnns sweep` tunes the construction in two stages, on the
search folds only (held-out folds are never touched):

- **Stage 1** trains the GNN on every combination in `model_grid`. That grid may sweep the
  shared data side (`params`, `features`, `extra_model_features`) and the GNN (`model`,
  including `model.train`, and `model_edge_attrs`).
- **Stage 2** fixes the data side at the stage-1 winner, so the baseline stays matched (same
  inputs, no graph), and trains the baseline on every combination in `baseline_grid`
  (`baseline` keys only, including `baseline.train`).

Each combination is trained once per seed. Each stage's winner is the combination with
the highest mean validation IC over its seeds (ties: the earlier one in grid order). Which
settings are tuned and which stay fixed, and why: [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md),
"Settings: tuned vs fixed".

1. Add a `sweep:` block to the graph file. Keys are paths in that file; each lists the
   values to try (a feature-window alternative is a whole `features.list`):

       sweep:
         seeds: [0, 1, 2]
         model_grid:
           params.window_bars: [20, 40, 60]
           model.hidden: [16, 32]
           model.train.lr: [0.003, 0.01]
         baseline_grid:
           baseline.hidden: [16, 32]
           baseline.dropout: [0.0, 0.1]

2. Run `gnns sweep`. Every combination is checked before anything trains; a key in the
   wrong grid, a fixed setting (`horizon_bars`, `walk_forward`, `model.name`, ...) or a
   path that doesn't exist stops it with the reason. `features.min_history_bars` is set to
   the longest window any `model_grid` combination needs (never below the file's value),
   so every combination is scored on the same folds; the sweep logs the fold count.
3. It logs to MLflow, all under one parent run named `sweep`:
   - one child run per stage combination and seed (tags `sweep.stage` 1 or 2,
     `sweep.combo`, `sweep.seed`, `sweep.overrides`), with validation metrics only
     (`<model>_val_ic` and `<model>_fold_val_ic` per fold): no test metrics or
     predictions, so nothing tempts selection by test;
   - one final run per seed (tag `sweep.stage: final`) pairing the two winners, made from
     the trained models kept in memory (no retraining): predictions, test metrics,
     training histories and permutation importance for both. `gnns sweep` backtests and
     charts each one, like a `gnns train` run;
   - on the parent: the resolved config and git SHA, dataset manifests, `sweep.yaml`,
     `results.csv` (one row per stage x combination x seed x fold, with the validation IC,
     the epochs trained and the epoch kept), `summary.yaml`
     (each winner, its spread over seeds, how many folds it won, and the GNN-vs-baseline
     lift per fold and seed) and `frozen.yaml`.
4. Freeze the result: `gnns sweep` prints `frozen.yaml` (the winners' values plus the
   derived `min_history_bars`), laid out like the graph file. Paste it into the graph
   file so `gnns train` and the final held-out run use the tuned values. The sweep never
   edits config itself.

If a job fails, the sweep stops and the parent run is marked failed; finished child runs
stay. There is no resume: rerunning starts over.

### Compare sweeps (to choose settings)

    gnns compare <reference> [<sweep> ...] [--csv table.csv] [--on return]

Takes the parent run ids of finished sweeps and compares every combination, per stage, with
the first sweep's winner: validation IC averaged over seeds within each fold, then the
difference over folds with its standard error, 95% confidence interval (Student t) and the
folds won, plus the spread over seeds and the median and largest kept epoch. With one sweep
it compares the sweep's combinations with its own winner. It prints what else differs between
the sweeps' settings, and stops if they ran on different dataset builds, folds or seeds. It
reads validation results only. `--csv` also saves each fold's validation IC. `--on return`
compares the validation IC against the forward return instead of each sweep's training
target, at the epoch each run kept: use it for sweeps trained on different `target:` blocks.

### Evaluate a fixed configuration (to report it)

    gnns evaluate <run_id>

Takes a sweep's parent run id (it uses the final runs, one per seed) or one `gnns train` run,
and reports on the search folds' test periods, from the saved predictions. One row per
ranking:

- the model and the baseline, with the seeds' ranks averaged into one score per stock and
  date (the main rows), and each seed on its own;
- the single-feature rankings in `eval.factors` (snapshot column: sign), on the same stocks
  and dates.

Per ranking: test IC with its t-stat and per-date spread, on every test date and on the
`unseen_` ones (dates in no fold's validation period, which never helped choose a setting),
before and from `eval.split_year`; `quantile_corr`, the rank correlation between score
quantile and mean return (1 = returns rise at every step to the top quantile); and
`spread_mean` / `spread_t`, the top 10% of names minus the bottom 10% per date. Then the
backtest of every ranking, and the model minus the baseline paired by fold with its 95%
confidence interval. Attached to the run under `evaluation/`: `scores.csv`, `portfolios.csv`,
`by_year.csv`, `by_fold.csv`, `lift.yaml`, the averaged predictions, the quantile chart and
the averaged models' backtest. It rebuilds the snapshots for the factor columns, so it stops
if the data was rebuilt since the run.

### Backtest

Needs the `benchmarks` universe built with the `backtest.benchmark` and
`backtest.risk_free` tickers (SPY and BIL in `config/universes/benchmarks.yaml`).

1. Set the `backtest` block in `config/config.yaml`:

       backtest:
         top_k: 3              # names held at each rebalance, equal weight
         exit_rank: null       # hold buffer (below); null = none
         weighting: equal
         cost_bps: [0, 3, 6]   # per side, on traded value; every level is reported
         benchmark: SPY
         risk_free: BIL

   A graph file's own `backtest:` block replaces these key by key, e.g. `backtest: {top_k:
   25, exit_rank: 50}`.

2. `gnns train` backtests every run it logs (and skips with a message if the benchmarks
   are not built). To backtest a run again, e.g. after changing `backtest:`, run
   `gnns backtest <run_id>`: it uses the run's saved predictions, horizon and bar with the
   current `backtest:` settings (including the selected graph file's, so select the run's
   own construction first), and replaces the run's backtest metrics, `backtest.*`
   tags and `backtest/` artifacts (including `manifest_benchmarks.json`, the benchmarks
   dataset it used).

Terms: the horizon (`horizon_bars`) is a length; a rebalance is one snapshot date where
the portfolio is set, then held for one horizon until the next rebalance, so each
rebalance's return is one label. "Per rebalance" figures and the rows of
`rebalances_<model>.parquet` count these. "Period" is kept for a fold's train /
validation / test periods (and the search and held-out periods).

At each rebalance the portfolio holds the `top_k`
highest scores at equal weight, entering at the next bar's open like the labels, and
trades back to those weights (turnover = sum of |target - drifted weight|; the first
rebalance buys from cash), paying `cost_bps` per side on the traded value.

With `exit_rank` (an integer >= `top_k`), a second portfolio trades the same predictions with
a **hold buffer**: a held name is kept while it ranks `exit_rank` or better, and only the
freed slots are filled from the top. Both portfolios are reported. The buffered one's metrics
and files carry `_buffered` after the model name (`mlp_buffered_ir_3bps`,
`rebalances_mlp_buffered.parquet`, `3_per_year_buffered.png`); the plain ones don't change.

Metrics per
model and cost level (suffix `_<bps>bps`): `ann_return`, `ann_vol`, `sharpe` (over the
risk-free return), `max_drawdown`, `max_dd_days` (longest time below a previous peak, in
trading days), `excess_return`, `tracking_error`, `ir` (vs the benchmark), `ir_t` (its t-stat)
and `ir_p_one_sided` (the p-value of "no better than the benchmark"), `win_rate`,
`win_rate_vs_benchmark`, `cost_drag`, and `excess_return_vs_universe`, `ir_vs_universe`,
`ir_t_vs_universe` (vs every scored name at equal weight, before costs); per model: `turnover` (one-way, per rebalance),
`turnover_annual`, `break_even_bps` (the cost at which the portfolio stops beating the
benchmark). Artifacts in `backtest/`: equity, drawdown and per-year charts (each year's
tick shows its rebalance count n, so partial years stand out), a per-rebalance table per
model (`rebalances_<model>.parquet`) and `backtest.yaml`. A held name without a
forward return stops the backtest with an error.

If you shrink `cost_bps` or remove `exit_rank`, the metrics that go with them stay on the run
from the earlier backtest; the `backtest.*` tags show the current settings.
