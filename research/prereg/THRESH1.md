# THRESH1: buy stocks when balanced funds are short of them, on any day of the month (main track)

Registered 2026-12-25, before any THRESH1 signal or return was computed. Source: Harvey, Mazzoleni and Melone, "The Unintended Consequences of Rebalancing"
(January 2026 version), the paper behind REBAL1; Amit, 2026-12-24 (asked for new ideas from a wide search). Count 236 -> 237 (252 with phase 1).

## Question

REBAL1 trades the paper's calendar half (the month's last five sessions). Does its other half, the threshold signal, pay on the other days of the month?

## Mechanism (PROTOCOL rule 10)

Many 60/40 and target-date funds trade when their stock weight drifts too far from target, whatever the date. After stocks fall behind bonds they have to buy
stocks. **Counterparty:** those funds; they care about tracking their target. **Why it isn't gone:** the flow is large and each fund's exact rule is private. **Decay:** first
public in January 2025. Vanguard's target-date funds have traded back only part of the way since December 2024, which should shrink it. Prediction written now: 12% that it passes.

**A built-in lie detector.** The paper finds nothing in 1961-1997, before these funds were large. If this rule also pays in those years, it is only buying dips
and the mechanism is wrong.

## Data

- Stocks: Ken French's daily US market return and T-bill rate, from July 1963. Bonds: a 10-year Treasury bought at par and revalued daily from FRED's DGS10.
- Real fund: SPY (Alpaca SIP, adjustment=all), 2016 on. Nothing dated 2025-10-01 or later.
- Check before any strategy return; the run stops if it fails: the made-up bond against IEF, 5-day correlation >= 0.95; stocks against SPY daily >= 0.98; a stock and
  bond return on every trading day.

## Signal and trade (fixed now)

- Simulate 26 funds at 60% stocks and 40% bonds. Fund k goes back to 60/40 at a close when its stock weight is at least 0.1k points off target (k = 0 to 25, so 0 to
  2.5 points; the paper's grid). The signal at a close is the average, over the funds, of stock weight minus 60%, measured before that close's trades.
- The signal is "low" when it is in the lowest fifth of its own values so far (at least 1,250 days of history; no future values).
- Low at close t: hold US stocks from close t+1 to close t+2. A run of low days is one holding. Otherwise T-bills. The day's wait makes it tradable; the paper uses none.
- The month's last five sessions are left out: REBAL1 already trades them. So every day counted here is new.
- Cost 0.02% of value for each buy and each sale. Buys only, no borrowing.

## Primary test (one run), January 1998 to September 2025

Daily value added = on held days, stock return over T-bills minus the average of the days not held (month-end days left out of both), minus costs; zero on other days.
**Pass (all):**

1. its mean > 0 with Newey-West t >= 3.0 (10 lags);
2. p < 0.01 against 5,000 circular shifts of the same holding pattern (keeps the runs together, breaks the link to the signal);
3. the held days' own mean return over T-bills after costs > 0, in the main sample and on SPY since 2016;
4. rule 11: the strategy's monthly return over T-bills has a Fama-French five-factor plus momentum alpha > 0 with t >= 2;
5. the lie detector: the same test on January 1969 to December 1997 has t < 2.

The average is taken over the whole period and not per year: a within-year average would favour buying after falls even on random data. t from 1.5 to 3 with 3 and 5
holding is a rule 19 near miss. A pass or near miss goes to Amit as a proposal; nothing trades without his yes.

## Reported alongside (decides nothing)

2010 on; April 2023 on (after the paper's sample); buying at the signal's own close; month-end days included; the mirror (bonds when the signal is in its highest
fifth); a plain dip rule with no fund in it (stocks minus bonds over 21 days in their lowest fifth); trades a year; dollars a year on $5,000; the deflated Sharpe with 252 trials.

## Result (2026-12-25, run 51698551560, registered in commit a3cb8bf82 before the run): FAILED

920 days held in 14 trades a year, 1998-2025: stocks lost 0.02% a held day after costs, 0.05 points worse than other days (t -0.90, shift p 0.79). Factor alpha -0.26% a month (t -1.78).
SPY since 2016: -0.05% a held day. Since the paper came out: -0.41% a held day (32 days). The one condition that holds is the lie detector (nothing before 1998 either).

Reported alongside: at the signal's own close the sign turns positive but stays small (+0.04 points a held day, t 0.67), so whatever is there is gone by the next close. A plain "buy the dip" rule did no better.
