# NX3-EARLY: NX3 entering as soon as the model can decide, before the open

Registered 2026-12-07, before any NX3-EARLY number is computed. Source: Amit, 2026-12-07, after the Nasdaq Night
Session started ("we need to buy when we have the result from the model"; decision card: "Add NX3-EARLY"). One idea.
Phase-2 count 213 -> 214 (phase 1 + phase 2 = 229). Paper only.

## Mechanism (rule 10)

NX3 decides pre-open news at 9:30 and enters at 9:31, because training defined a pre-open event's time as the open.
Most pre-open news lands between 4:00 and 9:30, and the pre-market already trades then. If part of NX3's edge is
the move the news causes before the open, entering at the first tight quote after the news keeps that part. Against
it: fewer headlines at decision time, pre-market prices are noisier inputs than the open, and pre-market spreads are
wider.

## Rules

- Events: NX3's pre-open events (first headline after the previous close and before 9:25 ET), per (symbol, day).
  In-session events are not part of either book in this test.
- Decision time tau = max(first headline time, 04:00 ET) + 1 minute. The night session (21:00-04:00) is left out of
  version 1: it has no history and NX3's live job can't run all night; a night version is a separate idea.
- Inputs at tau: the frozen NX3 version 1 model and cut, news inputs over the headlines up to tau, stock and market
  inputs at the previous close as in training, and the intraday inputs as training sets them for a pre-open event
  with the open replaced by the last SIP trade at or before tau (r_open = that price / previous close - 1,
  mins_open = 0, r_react = 0, rv30 missing; SPY the same way).
- Picks: fired events in tau order, up to 3 longs and 3 shorts a day (NX3's cap and tie-break).
- Entry: the first SIP quote at or after tau + 1 minute and before 9:30:00 with half-spread <= 0.5% (COST1's rule);
  a long pays the ask, a short receives the bid. No such quote: no trade (the slot does not pass on).
- Exit: the next session's closing auction, as NX3. Size $500 a trade. Costs measured: the quoted entry
  half-spread is in the fill; commission as in `config/risk.yaml`; no exit spread at the auction.
- Comparison book: NX3's own pre-open picks (3+3, entry 9:31, same exit), on the same measured-cost basis.

## Primary test (history, one look)

Out of NX3's training period, 2023-01-01 to 2025-09-30 (holdout from 2025-10-01 untouched), daily P&L of NX3-EARLY
minus NX3's pre-open book: mean > 0 with Newey-West t >= 2 (lag 5), days with no trade in either book counted as zero.
Reported, no rule: each book's own mean and t, per side, by year, the share of EARLY picks that NX3 also picked, and
the share of fired EARLY events with no tight quote.

## Forward

Pass or near-miss (mean > 0, t >= 1.5): a $5,000 ledger book on the Live tab next to NX3, decided live from 4:00
ET, same comparison at 100 EARLY trades. Fail: no book; the result stays in IDEAS.md.

## Prediction (written first)

EARLY minus NX3 about zero or slightly negative: pre-market spreads skip many picks and the earlier inputs are
noisier. P(pass) about 0.2.
