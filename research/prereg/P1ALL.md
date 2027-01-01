# P1-ALL: P1's cheap-stock shorts without the five-slot limit (penny track, forward only)

Registered 2027-01-01, before any P1-ALL trade exists. Source: the monthly review of 2027-01-01; Amit chose "Both tests, stop four" on its card the
same day. One idea. Phase-2 count 243 -> 244 (259 with phase 1). P1 (`P1.md`) is unchanged.

## Why

P1 shorts $1-5 stocks after offerings, delisting notices, reverse splits and late filings, with at most 5 positions shared with P2. From 2026-10-19 to
2026-12-31 (`state` branch, `paper/days/2026-12-31.json`) it turned away 74 borrowable signals because the slots were full and had closed 12 trades. At that
pace its 100-trade test takes until 2028. The same rule without the limit gets there in about half a year.

**Seen before (disclosed).** P1's 12 closed trades (+$85 in total). Nobody has computed what the 74 refused signals did.

## Rules

P1's exact signals, borrow check, next-open entry, stop, 20-day exit and costs in `config/risk.yaml` (2% a round trip, 20% a year borrow). Differences:

- Every borrowable signal is taken. No cap on positions, per-stock size, total size or open risk, and no drawdown pause. One open position per stock, as in P1.
- $100 a trade, always.

Ledger only: no orders. Written each night beside P1 on the `state` branch (`p1all_book`, `p1all_control_book` in `paper_day`), from the first night after the
merge, and not before 2027-01-04. Signals from before then are never added to the book.

Control: for each trade, one random borrowable $1-5 stock with no P1 event in 20 trading days, drawn the same night with P1's seed, shorted for $100 by the
same rules.

## Test (one look)

The first 100 trades **by signal date**, read on the first monthly review after all 100 have closed. Taking them by signal date matters: the first 100 to close
would hold too many that hit their stop. If there are fewer than 100 such trades by 2027-12-31 the result is UNDERPOWERED, never a pass.

**Pass (both):** the mean of trade minus its own control is above 0 with t >= 2.0, clustered by entry week, and the trades' own mean after costs is above 0. A trade
with no control (empty pool) counts only in the own mean. A position with no price for 10 sessions in a row (halted or delisted) counts at its last price and
is listed by name.

## Reported alongside (decides nothing)

Each event class; stops hit; the worst 10 trades; most positions open at once; the result with the night's logged Interactive Brokers fee instead of 20% a
year; P1's own book over the same nights; the 74 refused signals replayed with the same rules.

## Prediction (written first)

Probability it passes: 0.25. Many trades will share weeks and market moves, and penny costs are 2% a trade. A pass is evidence for the effect, not income: Amit's
broker accounts can't short. P1's own test goes on as registered and is a separate verdict, though the two share trades, so they aren't independent evidence.
