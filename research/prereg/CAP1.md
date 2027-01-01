# CAP1: how many slots a side for NX3 and NX3-HI (news track)

Registered 2026-11-28, before any number for a cap other than 3 is computed. Source: Amit, 2026-11-28: "can you
check on the data what is the sweetspot for them like maybe having instead of 3 each 4 each or 5 each". NX3's and
NX3-HI's cap-3 history and live days were seen first, so this history can only reject (PROTOCOL rule 4); a change
to a live book would need its own forward test. One idea, two arms. Phase-2 count 206 -> 207 (phase 1 + phase 2 =
222). NX3, NX3-HI and their live books are unchanged.

## Question

NX3 and NX3-HI take the first 3 fired longs and the first 3 fired shorts of the day, $500 each. Would 2, 4 or 5 a
side earn more per day above the random control?

## Rules

Everything is NX3's (NX3.md) or NX3-HI's (NX3HI.md: confidence |e|/cut >= 1.5): walk-forward models refitted each
year 2019..2025-09 with the same seeds, events, entry, next-close exit, costs, slots filled in time order, same-day
random control (as many of the day's real events, same sides). Only the cap changes, over {2, 3, 4, 5} a side.
Cap 6 or more is left out: 5 + 5 trades of $500 already fill the $5,000 book. Uncapped is NX3-ALL / NX3-ALL-HI,
separate books with their own sizing.

Daily score: the sum over the day's picks of (pick net - its control net), so it is dollars per $500 slot, not a
per-trade average (an average would always favour the fewest picks).

## Choice and one test

- Choose, per arm, on 2019-2023: the cap with the highest mean daily score. A cap within 5% of the best goes to the
  smaller cap (fewer trades, less capital).
- Test once, 2024-01 to 2025-09, per arm: the chosen cap's daily score > 0 with Newey-West (5 lags) t >= 2. If the
  chosen cap is not 3, it must also beat cap 3: paired daily difference (chosen minus cap 3) > 0 with NW t >= 1.5.
  If cap 3 is chosen, the result is "keep 3" (no change).
- Pass for an arm whose cap is not 3: a forward ledger shadow book next to that book (no orders), verdict at
  4 weeks and 30 trades, same paired rule.

## Reported, no rule

All four caps on both periods (score, per-trade net, picks per day, days with a pick); longs only and shorts only
(the IBKR account can't short yet); per year.

## Prediction (written first)

NX3-HI rarely has more than 3 high-confidence events a side, so caps 4-5 change few days there; for NX3, later
slots are later in the day and weaker, so the per-trade net falls as the cap rises. Probability a cap other than 3
passes for either arm: about 0.15.

## Amendment 1 (2026-11-28, before any CAP1 number exists)

Amit, 2026-11-28: "dont try just 3 vs 4 vs 5 try other mixing more short more long in general not just thoise
numbers maybe 6 maybe 2 etc". The grid becomes L long slots and S short slots, each 0 to 10, with 1 <= L + S <= 10
(65 mixes; 10 trades of $500 fill the $5,000 book). Long-only (S = 0) and short-only mixes are included, which
matters for a cash account that can't short. Each day's fired events are taken uncapped once with their paired
random controls, and a mix keeps the first L longs and first S shorts in time order with their controls, so every
mix is scored on the same draws. Choice on 2019-2023: highest mean daily score; any mix within 5% of the best goes
to the fewest slots. The one test on 2024-01..2025-09 is unchanged, with 3+3 as the baseline. With 65 mixes the
choice will flatter the winner on 2019-2023; that's why only the untouched 2024-2025 test counts. Still one idea
(count 207). Prediction: probability a mix other than 3+3 passes for either arm, about 0.2.

## Result and forward book (2026-11-28)

Run 46184218139. NX3 arm passed: 5+5 chosen on 2019-2023; on 2024-01..2025-09 its daily score was +5.95% of a
$500 slot over the random control (NW t 4.39) and beat 3+3 by +2.16% (t 2.44); own net +0.14% a trade on 8.8
trades a day (3+3: +0.17% on 5.7). NX3-HI arm failed (3+2 chosen, vs 3+3 t 0.38): it keeps 3+3.

Forward shadow book NX3-5X5 (`tracks/news/nx3x5_live.py`, ledger kinds nx3x5_day / nx3x5_settle on state-nx3, no
orders), from 2026-11-30: NX3's decided events, first 5 fired longs and 5 fired shorts in time order (shorts only
where easy to borrow), $500 a trade, control seed offset 300. Verdict at 4 weeks and 30 trades: NX3-5X5 minus
NX3's daily book P&L on the same days > 0 with NW t >= 1.5, and NX3-5X5's own net > 0. Written before any
forward NX3-5X5 day exists. Count stays 207.

## Stopped (2027-01-01, after the forward verdict)

NX3-5X5 failed its forward test (row CAP1 in IDEAS.md). Amit chose to stop it on 2027-01-01. Last signal day 2026-12-31; its open trades settle and the record
stays.
