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
