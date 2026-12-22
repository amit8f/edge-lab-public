# REBAL1: hold whichever of stocks and bonds lagged this month, over the month's last five days (main track)

Registered 2026-12-22, before any REBAL1 data was pulled or computed. Source: the 2026-12-22 research review
(Harvey, Mazzoleni & Melone, "The Unintended Consequences of Rebalancing"; two public replications); Amit,
2026-12-22 ("when do we start the new ideas?"). Count 225 -> 226 (241 with phase 1; BOOM-SURPRISE, 225, is on its
own branch).

## Mechanism (PROTOCOL rule 10)

Pension and 60/40 funds bring their stock and bond weights back to target near month end, so they sell what rose and
buy what fell, on a known date and whatever the price. **Counterparty:** those funds; tracking their target matters
more to them than a few basis points. **Why it isn't gone:** big traders do trade ahead of it; nothing about a $5k
account is special except that it costs almost nothing to try. **Decay:** published; one replication was flat in
2023-24. Prediction written now: 30% that it passes.

**What this can't show.** The published samples cover most of these years, so this is a replication on our own data
and costs, not independent proof. The years before 1997 are outside the paper's sample.

## Data

- Stocks: Ken French's daily US market total return (Mkt-RF + RF), as in TOM1.
- Bonds: a 20-year Treasury bought at par and revalued the next day, from FRED's DGS20 yield (price change plus
  interest for the calendar days held). A day with no yield (bond holiday) carries the last one. DGS20 has no gap from
  October 1993, so the sample is every month from November 1993 to September 2025 (383).
- Tradability check: SPY and TLT from Alpaca (SIP, adjustment=all), 2016 on.
- Data check, before any event return is printed; the run stops if it fails: French against SPY daily correlation
  >= 0.98; the made-up bond against TLT, daily >= 0.90 and over 5-day windows >= 0.95.

## Trade

With N trading days in the month: compare the two total returns from the previous month's last close to the close of
trading day min(15, N - 6). Buy the lower one at the close of day N - 5, sell at the close of day N (5 sessions). The
signal is always known at least one full session before the order. No shorts, no other filter. Round trip cost 0.04%
(two very liquid ETFs in the closing auction; overrides `config/risk.yaml`, as TOM1 did).

## Primary test

Control: 10,000 placebo sets; each draws, for every event, a random 5-session window of the same asset in the same
calendar year starting on a non-event day (default_rng(20261222)). Event excess = event net minus the mean net of all
5-session windows of that asset that year. **Pass (all):** mean excess > 0 with Newey-West t >= 3.0 (3 lags); placebo
p < 0.01; bootstrap 95% CI of the mean excess (10,000 draws of whole years) above 0; own mean net > 0; own mean net
> 0 on SPY/TLT 2016 on; at least 300 events. Rule 11's factor alpha isn't used: the same-asset, same-year baseline
already takes out the market's and the bond's own return. t between 1.5 and 3 with own mean > 0 is a rule 19 near-miss.

One run. A pass or near-miss goes to Amit as a proposal for a forward paper book; nothing trades without his yes.

## Reported alongside (exploratory, decides nothing)

Bond trades and stock trades separately; by year; 1993-2009 against 2010-2025; 2015 on; the bond bought every month;
the leader instead of the laggard; SPY/TLT with the same statistics.

## Result (2026-12-22, run 51143212430, registered in commit before the run): PASS

Data check passed: stocks against SPY 0.992 daily; the made-up bond against TLT 0.946 daily, 0.977 over 5 days.

| | n | own net per trade | excess over same-year windows | NW t | wins |
|---|---|---|---|---|---|
| Primary, 1993-11 to 2025-09 | 383 | +0.63% | +0.57% | 4.67 | 63% |
| SPY / TLT, 2016-02 to 2025-09 | 116 | +0.67% | +0.61% | 3.87 | 62% |

Placebo p < 0.0001; 95% CI of the excess +0.34% to +0.80%; every pass condition holds. Deflated Sharpe with 241
trials: 0.99 on the primary, 0.79 on the shorter ETF sample.

Reported alongside: bond trades +0.45% net (236, t 4.63), stock trades +0.93% net (147, t 2.95); 1993-2009 t 2.58,
2010-2025 t 5.05, 2015 on t 3.52. The bond bought every month: +0.35% net, t 4.16. The leader instead of the laggard:
+0.03% net, excess t -2.01, the direction the mechanism predicts.

Checks after the result (POST-HOC): without 2008 the plain t is 5.2; dropping the best and worst 5% leaves +0.50%
excess. 29 of 33 calendar years made money. Holding only these trades, the worst fall from a peak was 14.4% (5.9% on
SPY/TLT since 2016) and the worst single trade -12.6%. One SPY trade (April 2025) was recomputed by hand from another
price source and matched; TLT trades were not, because no second source was available.

**What it means.** One position of the whole account for about a quarter of the trading days, about 0.6% a month on
average with a 2.1% spread per trade: near $32 a month on $5,000. The rule was published before this test and the test
covers mostly the same years, so the forward record matters. At one trade a month a forward t of 2 needs about four
years, and rule 9's 100 trades about eight. No fills were tested: closing-auction prices are assumed.

## Amendment 1 (2026-12-22, before any forward trade): the paper book

Amit approved a paper book on 2026-12-22 (card "Start a paper book for the month-end rule tomorrow?", "Start
tomorrow"). Ledger only: no orders are sent. `tracks/main/rebal1_live.py`, state on `state-rebal1`.

- The rule above, unchanged, on SPY and TLT (Alpaca SIP, adjustment=all): $5,000 a trade, not compounded, 0.04% round
  trip, entry and exit at the official daily closes. First trade: December 2026 (buy at the close of December 23).
- The month's sessions come from `deploy/nyse_holidays.txt`. The choice (`rebal1_pick`) is logged after the signal
  day's close. If it's logged after 4pm ET on the buy day, that month is logged as missed and never traded.
  An unscheduled closure between the signal and the sale moves nothing: a missing close logs the month as missed.
- Control, logged with each result (`rebal1_settle`): the mean net of all 5-session windows of the same asset over the
  252 sessions up to the buy close. (The history test's same-year mean needs the year's future.)
- **Verdict, read once at 48 trades (about the end of 2030):** passes if the mean of net minus control has a
  Newey-West t >= 2.0 (3 lags) and own mean net > 0. With the history's average and spread, the expected t is about 2,
  so a real effect fails about half the time. Each December the running numbers are reported and decide nothing.
- Stops early only if the book is more than $1,000 (20%) below its peak; the history's worst fall was 14.4%.
- Rule 9 is unchanged: no real money before 100 closed paper trades unless Amit amends PROTOCOL.md.
