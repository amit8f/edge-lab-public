# OPPS1: the opportunity ledger and the daily mover census (research lab stage 1)

Registered 2026-12-17, before any number for it is computed. Source: Amit's approval of the research lab roadmap
(stage 1) on 2026-12-17, with his six conditions listed under "Rules" below.
**Descriptive only: no trading rule, no primary test, no p-values.** Logged in IDEAS.md, not counted as an idea
(count stays 221, 236 with phase 1). Any rule that follows from it is registered as a new idea and tested on data it
was not chosen on.

## Question
Every trading day: which stocks moved 8% or more (up and down), which of them did our systems see, score, fire on
and pick, and what did the news events we scored but did not trade go on to earn? The point is to say whether a missed
opportunity was lost at observation, prediction, selection, execution or the portfolio limits.

## What it reads (nothing it reads is changed)
- `state-nx3: nx3/nx3/days/<d>.json`: NX3's live day log. Every news event NX3 saw that day with its status (decided,
  missed, not in universe), its score `e`, fired or not, the skip reason, the entry quote, `seen_at` (from 2026-11-24)
  and the 8 model arms' scores `arm_e` (from about 2026-12-07).
- `state-boomshort: boomshort/ledger/days/<d>.json`: BOOM1's 20 pre-open picks for the day (logged at about 9:28 ET).
- Alpaca SIP daily bars (raw for price and dollar volume, all-adjusted for returns) and 1-minute bars for movers only.

## Outputs (orphan branch `state-lab`, folder `lab/`, append-only, hash-chained with `core/ledger.py`)
1. `news/<d>.parquet` (built the night after d, once d's trades have exited at the next close): one row per news event
   in NX3's day log. Fields: symbol, event time, `seen_at`, `decided_at`, status, `e`, the fire bar, fired, picked,
   the skip reason, entry quote, 20-day dollar volume, the 8 arm scores (missing before they were logged), and the
   outcome of every decided event under NX3's own rule (entry 1 minute after the event or the open, exit the next
   close, `config/risk.yaml` costs, side = sign of `e`), whether it was traded or not.
2. `movers/<d>.parquet` (built the night of d): every stock with a previous raw close >= $1 whose day was an 8% move:
   close-to-close all-adjusted return >= +8% or <= -8%, or a regular-session high >= +8% or low <= -8% against the
   previous close. Fields: direction (up, down; a stock touching both is labelled by the first touch), tier (main:
   price >= $5 and 20-day median dollar volume >= $5M; penny: $1-5 and >= $1M; thin: the rest), open gap, close
   return, high and low, time of the first 8% touch (from 1-minute bars), and the reactive view: price 1 and 5 minutes
   after the first touch and the remaining move to the close in the move's direction, before and after costs.
   Then what our systems knew: NX3 events for the stock that day (first `seen_at`, before or after the touch),
   best decided `e`, fired, picked, skip reason, and BOOM1 pick and rank (the predictive view).
3. `health/<d>.json`: every input checked (present, written on time, row counts, share of the universe with a bar),
   the last run of each live workflow and any failure in the past 24 hours. A missing input is reported as missing,
   never filled with zeros.
4. `summary.json`: the last 20 days for the dashboard's Opportunities tab.

## Miss labels (for each 8% mover, from the news and BOOM1 paths; first that applies)
- `picked`: in NX3's six picks that day.
- `selection: side full`: NX3 fired in the move's direction but its side already had 3 picks.
- `execution: not borrowable`: fired short in the move's direction but the stock was not easy to borrow.
- `prediction: wrong side`: NX3 fired against the move.
- `prediction: below bar`: NX3 scored it but did not fire.
- `observation: late`: NX3's first sighting came after the first 8% touch.
- `observation: filtered`: NX3 saw news but the stock was outside its universe, or the event was missed.
- `observation: no news`: no NX3 event for the stock that day.
BOOM1 is reported beside these as its own column (predictive track), since it picks stocks before the open without a
direction. Portfolio limits (10% per stock, drawdown pause) belong to the paper accounts and are added in stage 2.

## Rules (Amit's conditions, 2026-12-17)
- Up and down movers are both recorded.
- Scored but rejected opportunities are tracked, with outcomes.
- Observation times are the ones written live (`seen_at`, `decided_at`); nothing is re-timed after the fact. Before
  2026-11-24 the log has no `seen_at`, so `decided_at` is used and the column `seen_src` says so.
- Every row says where it came from: `origin` = `live_log` for anything read from a live log, `eod_bars` for the
  census itself (measured after the close by design), and `backfill` = true for days built after the night they
  belong to. Nothing in OPPS1 replays a model.
- Missing data and failed jobs are written to `health/` and shown on the dashboard.
- No existing model, book, order path or workflow is changed; OPPS1 only reads their logs.

## Known limits
- The census uses regular-session bars only; pre-market moves show up as the open gap.
- NX3's universe and log start on 2026-10-26; days 2026-10-26..28 are NX3's own bug days and are flagged.
- 8% is fixed from the BOOM work; other sizes are a later amendment, decided before any result.
