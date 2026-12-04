# LONG-ENS3Q: NXM-ENS longs, first 3 a day with a tight quoted spread, real quotes (news track)

Registered 2026-12-03, before any LONG-ENS3Q number is computed. Source: ChatGPT's revised assessment of LONG-ENS5
(2026-12-03), which asked for the 0.5% entry-spread filter as the primary money test, the same filter on the random
control, and measured costs in history. Amit chose "Amend + history" on the card "Add the spread filter to the
buy-only paper books before they start?". One idea. Phase-2 count 212 -> 213 (phase 1 + phase 2 = 228).

What's known before this test: LONG-ENS5's A book (first 3 ENS longs, $500, flat 0.41% cost) made +0.143% a trade,
own t 1.16 (`LONGENS5.md`). COST1 found real SIP spreads wider than the flat cost (median 0.55% round trip) and that
skipping entries with a quoted half-spread above 0.5% helps (t 5.08 vs no skip). EXEC1: the closing auction has no
exit spread. Those results used other books; this one has never been run with quotes.

## Question

Do NXM-ENS's first 3 longs a day, after dropping names whose quoted entry half-spread is above 0.5%, make money on
their own with real (quoted) entry costs?

## Rules

- Model: NXM's ENS arm unchanged (`NXM.md`), walk-forward test-year effects from NXM-VOTE's cache (`e_ENS`, effect /
  cut), fired at e_ENS >= 1. Events, entry minute and price, next-close exit as NXM. History 2019-01 to 2025-09;
  the holdout from 2025-10-01 stays untouched.
- Candidates per day: the first 10 fired longs in time order. Control candidates: the first 10 of the day's events
  in a seeded random order (seed 20261204), taken long.
- Entry quote: the quoted half-spread at the entry minute (COST1's `quote_at`, Alpaca SIP quotes), fetched once per
  month into `cache/nxvote/l3q`. Eligible: half-spread <= 0.5%; no quote = eligible (COST1's rule).
- Book: the first 3 eligible picks a day, $500 each, as % of a $5,000 account. Control: the first 3 eligible control
  candidates, same size.
- Costs: the quoted entry half-spread (flat half-spread where no quote), no exit spread (closing auction),
  commission and fees from `adaptive/costs.py` at $500. Borrow 0 (longs).

## Primary test

The book's own daily P&L (dollars / $5,000, days with a trade): mean > 0 with Newey-West (5 lags) t >= 2, AND book
minus filtered control, paired by day, NW t >= 2.

## Reported, no rule

- Quote coverage; share of picks skipped by the filter.
- The same book with the flat 0.41% cost; the unfiltered first 3 with measured costs.
- 2019-2023 and 2024-Sep 2025 separately; per year; daily swing; share of profit from the top 5 days.

## Prediction (written first)

A's +60% over 6.7 years came with a flat cost. Quoted entry spreads should cost roughly what the flat half did on
liquid names and more on thin ones; the filter drops the thin ones, and the auction exit saves about 0.07% a trade.
Net per trade near +0.15-0.2%, own t about 1.3-1.8. P(primary passes) about 0.2, since own t >= 2 has never been
reached by a single news book in history.

Code: `tracks/news/longens3q_study.py`, nx3-study stages `longens3q_quotes` (rerun until "quotes done") then
`longens3q`. Result: `research/results/LONGENS3Q/LONGENS3Q_result.json`.

## Result (2026-12-04, run 47382966543): FAILED, narrowly

`research/results/LONGENS3Q/LONGENS3Q_result.json`, 2019-01 to 2025-09, quotes for 96% of 25,863 candidates; the
0.5% filter skipped 40% of the fired longs.

| | Trades | Net per trade | Total % of $5,000 | Daily swing | Own t | vs random t |
|---|---|---|---|---|---|---|
| Filtered first 3, measured costs (primary) | 3,625 | +0.22% | +80.0% | 1.07% | 1.85 | 2.75 |
| Same trades, flat 0.41% cost | 3,625 | +0.02% | +6.3% | | 0.15 | |
| Unfiltered first 3, measured costs | 4,216 | -0.09% | -37.2% | | -0.70 | |
| Random control, same filter | | -0.15% | -77.5% | | | |

Own t 1.85 misses the 2.0 bar; beating random (t 2.75) passes. Per year (% of $5,000): 2019 +11, 2020 -15, 2021 +6,
2022 +14, 2023 +33, 2024 +8, 2025 (to Sep) +22. Both halves are positive (2019-23 +0.19%/trade t 1.34, 2024-Sep 2025
+0.33%/trade t 1.38). Top 5 days = 47% of profit. Prediction gave 0.2.

What it shows: the spread filter is what turns ENS's longs from losing (-0.09%) to earning (+0.22%) with real
quotes, and the names it keeps cost less than the flat 0.41% history charged. The LONG-ENS5 forward books already
use this filter (Amendment 1), so the forward record decides. Idea count 213 (228 with phase 1).
