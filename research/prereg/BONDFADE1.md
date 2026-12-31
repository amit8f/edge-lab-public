# BONDFADE1: bet against long Treasuries just after month end (main track)

Registered 2026-12-30, before any BONDFADE1 number was computed. Source: "Two Calendar Effects at the Month Boundary" (Beyond Passive Investing, 2026-04-05,
https://beyondpassive.substack.com/p/two-calendar-effects-at-the-month), found in the 2026-12-30 search of theses and interviews Amit asked for; Amit, 2026-12-30 ("yes").
Count 242 -> 243 (258 with phase 1).

**Seen before (disclosed).** The source reports, on TLT from August 2002 to June 2025 and before costs, that shorting TLT for a month's first five sessions made 0.68 points a trade more
than usual when stocks had beaten bonds in the month before. It picked five days after looking at the same data. It also names trading day 3 as TLT's weakest (t -2.9). So 2002 to 2025
repeats known ground, and only November 1993 to July 2002 is new. REBAL1 (passed), REBAL2, AUCTION1, FEDTLT1 and THRESH1 used the same bond series; none of them measured a month's first sessions.

## Mechanism (PROTOCOL rule 10)

When stocks beat bonds during a month, balanced funds buy bonds near month end to get back to target (REBAL1 rides along). When that buying stops, the price it pushed up slips back.
**Counterparty:** those funds, which paid the high price because tracking their target matters more to them. **Why it isn't gone:** the profit is small, needs a short, and lasts a few
days. **Decay:** REBAL1's paper and this post are both public. This is a relative of REBAL1, not a separate bet. Prediction written now: 30% that it passes.

## Data

- Stocks: Ken French's daily US market total return. Bond: the 20-year par Treasury from FRED's DGS20. Both as in REBAL1.
- Real fund: TLT, 2016 on (Alpaca SIP, adjustment=all).
- Data check before any event return; the run stops if it fails: daily correlation of stocks with SPY >= 0.98, five-day correlation of the made-up bond with TLT >= 0.95, at least 180 events.

## Trade

Signal: REBAL1's own, unchanged. If the stock market's total return beat the bond's from the previous month's last close to the close of trading day 15, the month counts. Short the bond at
that month's last close, buy it back at the close of the fifth session of the next month. The signal is known at least five sessions before the order. Other months: no trade.
1993-11 to 2025-09, whole windows only. Cost 0.05% a trade: 0.04% round trip, plus 0.01% for borrowing the shares for a week. No interest is credited on the cash from the short.

## Primary test (one run)

Net return per trade minus the average net result of shorting the bond for 5 sessions from every day of that calendar year; 10,000 placebo sets draw windows starting on other days of
the year (seed 20261231). **Pass (all):** mean excess > 0 with Newey-West t >= 3.0 (3 lags); placebo p < 0.01; 95% interval from resampling years above 0; own mean net > 0; own mean net > 0
on TLT since 2016; at least 180 events; **and on shorts opened before August 2002, the years the source never saw, mean excess > 0 and own mean net > 0.** The same-year baseline stands in
for rule 11's factor alpha, as in REBAL1. t from 1.5 to 3 with own mean > 0, and the last condition holding, is a rule 19 near miss. Anything else is a failure.

One run. A pass or near miss goes to Amit as a proposal; nothing trades without his yes.

## Reported alongside (decides nothing)

1993-2009, 2010 on, 2015 on, 2022 on, and before and after August 2002; by year; each of the five sessions alone; the same short in every month and in the months when bonds had won;
buying stocks over the same windows; the deflated Sharpe with 258 trials.

## Result (2026-12-30, run 52710169077, registered in commit a5a6d4f07 before the run; count 243, 258 with phase 1): FAILED

Data check passed: stocks against SPY 0.992 daily; the made-up bond against TLT 0.977 over five days; 235 events, 64 of them before August 2002.

| | n | own net a trade | excess over that year's usual short | NW t | wins |
|---|---|---|---|---|---|
| Primary, 1993-11 to 2025-09 | 235 | +0.21% | +0.34% | 3.07 (3 needed) | 54% |
| **Before August 2002 (the source never saw it)** | 64 | **-0.08%** (above 0 needed) | +0.11% | 0.61 | 44% |
| Since August 2002 | 171 | +0.32% | +0.43% | 3.19 | 58% |
| TLT, 2016 to 2025-09 | 78 | +0.40% | +0.47% | 1.79 | 56% |

Placebo p 0.0002; 95% interval +0.16% to +0.52%. Every condition holds except own net above 0 in the years the source never saw. Deflated Sharpe with 258 trials: 0.54.

Reported alongside: 1993-2009 excess +0.24% (t 1.74), 2010-2025 +0.44% (t 2.56), 2015-2025 +0.44% (t 1.97), 2022-2025 +0.41% (t 0.94, 29 trades). In months when bonds had won, the same
short has no excess (+0.05%, t 0.36), as the mechanism says. The bond falls most on the first session (-0.13%), then the third and fifth (-0.07% and -0.06%); a usual day is +0.02%. Worst trade -6.8%
(February 28 to March 6, 2020); worst fall, trades added up, 20%.

**What it means.** The pattern is there in the years its author searched and too weak to pay in the years nobody had. No paper book is proposed: this plan says anything but a pass or a near
miss is a failure, and the condition that failed was put in to catch exactly this.
