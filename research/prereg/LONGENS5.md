# LONG-ENS5: NXM-ENS longs only, 3 names vs 5 names at the same money (news track)

Registered 2026-12-03, before any LONG-ENS5 number is computed. Source: a ChatGPT review of the 2026-12-03 briefing
(`/mnt/project-files/reports/Briefing for ChatGPT 2026-12-03.md`), which asked for a long-only book (Amit's real
account can't short until margin is approved) and pointed out that CAP1 compared 5+5 against 3+3 with more money
deployed and against random, so it never showed that more names lower the daily swing. Amit chose "All three" on the
card "Register the three follow-ups from ChatGPT's review?" the same day. Two of the three (TIE1, COST2) turned out
to repeat NX3-TIE and COST1/EXEC1 and are not registered. One idea. Phase-2 count 211 -> 212 (phase 1 + phase 2 = 227).

ENS-HI's long side in history is already known (+0.35% a trade, ENSHI_result.json), so history here can only
reject; the forward books decide.

## Question

Does NXM-ENS's long side make money on its own, and does spreading the same $1,500 over 5 names instead of 3 raise
the own-money t of the daily P&L?

## Rules

- Model: NXM's ENS arm unchanged (mean of five models' effect / cut, `NXM.md`), fired at |e| >= 1 (its own cut).
  Walk-forward fits, events, entry minute and price, next-close exit and costs as NXM. Holdout from 2025-10-01
  untouched for history.
- Longs only: the first fired events with e > 0 in time order (NXM's order, ties by symbol), no shorts.
- Books, all as % of a $5,000 account:
  - A (control): first 3 longs, $500 each ($1,500).
  - B (primary): first 5 longs, $300 each ($1,500).
  - C: first 5 longs, $500 each ($2,500).
  A day with fewer fired longs holds what it has; B still sizes $300 each.
- Costs: `adaptive/costs.py` at each book's own position size (commission minimums hit $300 harder), borrow 0.
- Random control: the same number of the day's real events at random, taken as longs at the same size (NX3's
  control draw, `only=1`).

## Primary test (history, 2019-01 .. 2025-09)

Book B's own daily P&L (dollars / $5,000, days with a trade): mean > 0 with Newey-West (5 lags) t >= 2, AND B's
t above A's t.

## Reported, no rule

- A and C the same way; B minus A paired by day; each book minus its random control (NW t).
- Per year; daily standard deviation; worst day; share of profit from the top 5 days.
- Measured costs where COST1's quote cache has the trade (`cache/nx1/nx3/cost1`, NX3-ALL-HI's trades): coverage,
  and B's net with quoted half-spreads in place of the flat spread (`cost1_study.measured_net`), and with COST1's
  0.5% entry half-spread skip.

## Forward (whatever history shows; history can only reject the money case)

Three ledger books from the first session after merge (no orders), from NX3's decided events and the inputs logged
at decision time, NXM-ENS's model: A, B and C as above, plus the 5-long random control. Ledger kinds `longens5_day`,
`longens5_settle`. Verdict at 60 trading days AND 100 closed B trades: B's own net per trade > 0 and B minus its
control NW t >= 2 on daily means (PROTOCOL rule 25). A and C reported.

## Prediction (written first)

The long side carries history's profit, but 3 vs 5 names at the same money changes the mean little and the swing by
about 1/sqrt(5/3), so B's t rises about 25% over A's. From ENS's 1.65 on both sides, a long-only t near 1.5-2.
P(primary passes) about 0.3.

## Result (2026-12-03, run 47195453048): FAILED

`research/results/LONGENS5/LONGENS5_result.json`, 2019-01 to 2025-09, NXM-ENS longs only, flat costs:

| Book | Trades | Net per trade | % a day | Total % of $5,000 | Daily swing | Own t | vs random t |
|---|---|---|---|---|---|---|---|
| A (3 x $500) | 4,216 | +0.143% | +0.038% | +60.2% | 1.19% | 1.16 | 3.41 |
| B (5 x $300) | 6,132 | -0.009% | -0.002% | -3.4% | 0.92% | -0.08 | 6.48 |
| C (5 x $500) | 6,132 | +0.092% | +0.036% | +56.5% | 1.53% | 0.84 | 6.46 |

B's own t is -0.08 (needs >= 2 and above A's 1.16), and B minus A per day is -0.040% of the account, t -2.64.
Five names did lower the daily swing (0.92% against 1.19%), as predicted, but the mean fell much more for two reasons:
the 4th and 5th longs are weaker (C +0.092% a trade against A's +0.143%), and $300 positions pay more cost per
dollar than $500 ones (B against C, same trades: -0.10% a trade). Every book lost in 2020 (A -66%, B -55%, C -81% of
$5,000). The A book's top 5 days are 62% of its profit. Measured spreads: no COST1 quote files in the cache, so not
reported. Prediction gave 0.3.

The forward books run as registered (the money case is decided forward), but on this history B is not expected to
beat A.

## Amendment 1 (2026-12-03, before any forward data)

Source: ChatGPT's revised assessment of this result (2026-12-03) and Amit's choice "Amend + history" on the card
"Add the spread filter to the buy-only paper books before they start?". Written before the first forward day
(2026-12-04), so no forward number exists. It changes only the forward books; the history result above stands.

- Candidates: each day's first 10 fired NXM-ENS longs in time order, one per symbol. Control candidates: the first
  10 of the day's decided events in a seeded random order, one per symbol, taken long.
- Eligible: a candidate whose quoted half-spread at its entry minute is <= 0.5% (COST1's `quote_at` and `keep_mask`;
  no quote = eligible, COST1's rule). The same filter applies to the control.
- Books: A = first 3 eligible at $500, B = first 5 eligible at $300 (still primary), C = first 5 eligible at $500;
  control = first 5 eligible control candidates at $300.
- Costs measured: the entry half-spread as quoted (flat half-spread where no quote), no exit spread (closing
  auction, EXEC1), commission and fees as `adaptive/costs.py` at each book's size. B with the old flat cost is logged
  for reference.
- Verdict at 60 trading days AND 100 closed B trades, three-way, replacing the rule above:
  - Promising: B's own net per trade > 0 after measured costs AND the one-sided 90% weekly block-bootstrap CI of
    B minus control (daily, dollars / $5,000) is above 0.
  - Fail: B's own net per trade <= 0 AND B minus control mean <= 0.
  - Inconclusive: anything else; the books keep running and the verdict is read again at 120 days.
- Reported, no rule: the verdict with costs +10 bp per trade (stress), share of profit from the top 5 days, the
  two halves of the window, A and C the same way.

Code: `tracks/news/longens5_live.py` (kinds `longens5_day`, `longens5_settle`). Idea count unchanged (212).

## Note 2026-12-04: execution audit (logging only)

Owner's choice after the outside review of LONG-ENS3Q: no new idea, count stays 213. From the first settle on, the
live job also logs each candidate's rank, bid/ask, quote sizes and quote age, whether it was eligible and which
book took it, and writes `longens5/audit.json`: quote coverage, share skipped as too wide, spread and quote-age
spread, ranks book A took, and book A's daily t over every settled day (no-trade days count as zero), next to
LONG-ENS3Q's history (quotes found 96%, skipped 40%, +0.22%/trade, t 1.85). Nothing in the rules, books or verdict
changes; the audit is for checking that live fills match the history's assumptions.
