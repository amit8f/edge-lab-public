# GAP1: does NX3 lose when the opening jump has already priced its news? (idea 221 / 236 with phase 1)

Registered 2026-12-16, before any result exists. Source: Amit, 2026-12-16 (research swarm, decision card "That + 3
ideas"). Based on Dehkordi et al., "Thinking Fast, Trading Late" (arXiv 2611.03985): LLM readings of pre-open news
predict the overnight gap but nothing after the open; in their sealed 2026 S&P 500 test nothing survived 10bp costs.
Earlier in-house hint (AUTO2's program, written 2026-11-28): NX3-HI buys after a big jump before entry did better
(+0.94%) than after a small one (-0.95%), the opposite direction. So the test is two-sided.

**Question.** Is NX3's per-trade net different when the price had already moved in the bet's direction between the
previous close and entry?

**Measure.** For each NX3 trade, `gap_with` = side x (entry / previous raw close - 1), side +1 for a buy, -1 for a
short; entry as logged (9:31 for pre-open news). Tercile cut points come from 2019-2022 trades and are applied to the
later years.

**Data.** NX3's fired trades (firing line 1.0, 3+3 cap) from NX3's walk-forward, 2019-01 to 2025-09 (holdout from
2025-10 untouched). Forward: NX3 and NX3-HI settled ledger trades, descriptive only.

**Primary test (one look).** On 2023-01 to 2025-09 trades: mean net of the top `gap_with` tercile minus the bottom
tercile, standard error from a bootstrap over days (2,000 draws); |t| >= 2. If positive (moves with the bet keep
going) the follow-up is a "skip trades against the gap" rule; if negative (priced in) a "skip trades already moved"
rule. Either follow-up is a new registration tested forward. Exploratory: buys and shorts apart; NX3-HI; the size of
the news-implied move minus the gap.

**Prediction (written first).** Our own hint and NX3's design (it sees the open move as an input) point to
continuation, not to "priced in". P(|t| >= 2) about 0.35.

## Clarification 2026-12-16 (before the run; how the data is put together)

The fired trades come from `research/results/NX3/NX3_fired_trades.csv` (NX3's walk-forward, every fired event with
its side and net after costs). Each is matched to the stock's first real event that day in NX3's event table for its
time, entry and previous close, then capped at the first 3 buys and 3 shorts a day by time. The previous close used is
the adjusted one (`prev_ac`), which is on the same price basis as `entry`; the raw close would be wrong across splits.
Code: `tracks/news/gap1_study.py`, stage `gap1` of nx3-study.yml.
