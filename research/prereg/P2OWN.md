# P2-OWN: P2's guidance-raise longs with their own slots (penny track, forward only)

Registered 2026-12-01, before any P2-OWN trade exists. Source: monthly review 2026-12-01; Amit chose "All three" on
the review card the same day. One idea. Phase-2 count 209 -> 210 (phase 1 + phase 2 = 225). P1 and P2 are
unchanged.

## Why

P2 (`P2.md`) shares the penny track's 5 positions with P1. From 2026-10-19 to 2026-11-27 P2 had 28 signals and
entered none: every one was rejected as "max positions" because P1's shorts held the slots (`state` branch,
`paper/days/2026-11-27.json`, `book.rejected`). P2 as registered can't be tested, and its live rule can't change,
so this is a new book.

## Rules

P2's exact signals, entry, stop, sizing and 5-day exit, and the costs in `config/risk.yaml`, with its own 5 positions
that P1 can't use. Ledger only (no orders), written after each close beside the P1/P2 book on the `state` branch.
Control: for each P2-OWN entry, one same-day random $1-5 liquid stock (P2's universe) bought at the same open with
the same exit rules, seeded by the day.

## Forward test

PROTOCOL rule 20: at 60 trading days and 30 closed trades (or 2027-12-31), book minus control per day, NW t (5 lags)
>= 2, and own mean net per trade > 0. There is no history screen: P2's phase 1 history (I-13) is in sample and
disclosed.

## Prediction (written first)

P2 fired 28 times in about 6 weeks, so 30 closed trades take about 7 weeks. Probability it passes: about 0.15
(phase 1's result was in sample, and penny costs are 2% a round trip).
