---
name: data-issues
description: Research the open issues `gnns check-data` lists in data/sp500/checks.csv (or a failed `gnns build-universe`) and propose a reviewed row for each, a fix in config/universes/overrides.csv or an accepted row in config/universes/accepted.csv, with evidence, for the user to review. Use after each raw build, when the build fails on identifiers, or when asked to review the data checks.
---

# Data issues

The builds apply uniform rules; `gnns check-data` lists everything left for a person to
look at, one issue per row of `data/sp500/checks.csv` (`check, security_id, first, last,
detail`). Your job: research each open issue and end it with one reviewed row, or a code
change when a rule is wrong for every security alike. Rules:
docs/CONTRACTS.md, "Data checks" and "Identifiers". Never edit anything under `data/`: the
next build overwrites it, and nobody could review it.

Two kinds of row:

- **A fix,** in `config/universes/overrides.csv` (`security_id, id_type, value,
  valid_from, valid_to, note`). It replaces what the build derived for that security and
  `id_type` on the dates it covers (an empty `value` only removes); for `ticker_massive`,
  the build also fetches that symbol's bars. A `switch_ratio` row sets a CRSP record
  switch's terms. Prices and returns are never set by hand.
- **Accepted,** in `config/universes/accepted.csv` (`check, security_id, first, last,
  note`): the issue's own row from `checks.csv`, with a note saying what you found and why
  nothing needs to change. One row per issue, after looking at that security on that day:
  never a row covering a whole date or many issues at once, so a new problem is never
  hidden. It changes nothing in the build and drops that issue from later runs.

## Data rules

- You may read what an issue needs: Datastream rows, Massive bars, the universe table, the
  WRDS extracts (CRSP included) and `checks.csv`. The user allowed this for data-issue
  review (2026-12-08). Outside that work, keep CRSP to aggregates.
- Notes in `overrides.csv` are committed to git: describe CRSP evidence in words ("CRSP's
  delisting return matches the 1:2 exchange ratio"), never paste CRSP rows or prices.
- **Secrets:** never read `.env`.

## Steps

1. **Collect the issues.** Run `gnns check-data` (or read the build's error) and group
   `checks.csv` by check.
2. **Research each one.** Useful tools:

       python scripts/override_evidence.py <security_id> --symbols <candidates> --start <d> --end <d>

   It prints Datastream's tickers around the dates and Massive's bars per candidate symbol
   with the log moves at both ends (within 0.2 counts as continuous). Load the universe
   table (`gnns.data.universe.load`), the raw bars and the WRDS extracts
   (`gnns.data.wrds.load`) for the rest. Public facts (a press release, an exchange notice)
   are good evidence; cite them in the note.
3. **Choose the outcome** from the table below. If the evidence is ambiguous, write no row:
   report the issue and what you found.
4. **Write the row.** Dates are the exact span the evidence supports. The note says what
   happened and what shows the outcome is right, with dates and Massive or public prices.
   Existing rows are the model, e.g. Sun Microsystems: "Datastream ticker history stops at
   SUNW (2007) and misses JAVA ...; Massive JAVA bars end 2010-01-26 at 9.49 (deal price
   9.50)".
5. **Verify.** For a fix, rerun `gnns build-universe`, `gnns build-data` and
   `gnns check-data`: the issue is gone, nothing new appears for that security, and the
   CRSP return match doesn't get worse. For an accepted row, `gnns check-data` alone.
6. **Hand over.** Commit the rows on the working branch. Give the user one line per row
   (security, outcome, evidence) plus anything left open. The user reviews before any
   merge.

## Which outcome for which issue

| Check | Usual cause | Outcome |
| :-- | :-- | :-- |
| Build fails: two securities share an identifier on a date | a reused ticker, or Datastream switching a day early or late | a fix: an empty `value` on the wrong security for those dates, or a `ticker_massive` row moving the span |
| `member_without_bar`, no Massive symbol | Datastream's ticker history misses the ticker the security traded under | a `ticker_massive` fix for that ticker and span |
| `member_without_bar`, a long run with a symbol | Massive spells the ticker differently for part of a span (Viacom B: `VIA.B` on the NYSE, `VIAB` after its Nasdaq move) | a `ticker_massive` fix for the other spelling and that part of the span |
| `member_without_bar`, a session or two | an all-day trading halt (FDA advisory committees: REGN, VRTX, BIIB) | accepted, citing the halt |
| `member_without_bar` before a security's first bar | a spinoff S&P lists before it trades (Millrose, 2025) | accepted |
| `permno_gap` | Datastream's CUSIP history has a hole, or a CUSIP change dated more than one session from CRSP's | a `cusip` fix with Datastream's own CUSIP from both sides; else accepted |
| `member_without_mktcap` | follows a `permno_gap` or a missing CRSP price | fix the PERMNO gap; else accepted |
| `permno_switch` | a reorganization or exchange: CRSP closes one record and opens another | check the factor against the deal terms (a 1-for-2 exchange is a factor near 0.5) and what a share trading up to the switch got; accepted if it matches. If CRSP's delisting return is another holder's consideration (e.g. prorated cash electors), a `switch_ratio` row (new shares per old, dated the event day) plus an accepted row |
| `delisting_gap` | Datastream gave the stock a new code (a successor infocode trades on) | a fix linking the successor if it is the same stock; accepted if the gap is genuine and small |
| `delisting_without_return`, `stopped_without_delisting` | CRSP has no final value, or the bars stop for another reason | find why; accepted with the reason, or a fix if the identity is wrong |
| `close_vs_crsp`, `open_vs_crsp` | a bad Massive print (it reverses the next day; CRSP's price is inside Massive's high-low range) | accepted, unless many on one security |
| `adjustment_vs_crsp`, `distribution_unapplied`, `factor_without_distribution` | a distribution the rules can't place | find why; a code change if a rule is wrong, else accepted |
| `ending_type_distribution` | a merger/exchange-type distribution while the stock keeps trading (a spinoff-like exchange) | accepted once you've confirmed the stock kept trading under the same PERMNO |
| `invalid_bars_dropped` | bad vendor bars | accepted; report many on one security |
| `list_entry_not_in_universe` | a Datastream placeholder line (before a spinoff joins) | accepted, naming the spinoff; if it is a real security, `ticker_datastream`/`cusip` fixes from Datastream's own data |
