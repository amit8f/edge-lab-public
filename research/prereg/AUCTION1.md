# AUCTION1: buy long Treasuries right after an auction (main track)

Registered 2026-12-24, before any AUCTION1 return was computed. Source: Lou, Yan and Zhang (2013), "Anticipated and Repeated Shocks in Liquid Markets"
(from memory, not re-read today); Amit, 2026-12-24 ("do all of them"). Count 235 -> 236 (251 with phase 1).

## Question

Do long Treasuries earn more than usual over the five sessions after a 10-year or 30-year auction?

## Mechanism (PROTOCOL rule 10)

The Treasury sells a large, known amount on a known date. Dealers have to buy it, so they push prices down first to be paid for the risk, and prices recover as
they sell the bonds on. **Counterparty:** dealers with limited balance sheets, and the Treasury. **Why it isn't gone:** the profit per event is small and
needs someone willing to hold rate risk. **Decay:** published in 2013. Prediction written now: 20% that it passes.

The published sample covers 1980 to 2008, so 1993 to 2008 is a repeat of known ground and only the later years are new.

## Data

- Auctions: the Treasury's public auction list (fiscaldata.treasury.gov). Plain notes and bonds, new or reopened, with 9.4 to 10.3 or 29.4 to 30.4 years left.
  Inflation-linked and floating-rate ones are left out. Dates are announced days ahead, so nothing is known early.
- Bond: the 20-year par Treasury from FRED's DGS20, as in REBAL1. Real fund: TLT, 2016 on (Alpaca SIP, adjustment=all).
- Data check before any event return; the run stops if the five-day correlation with TLT is below 0.95, there are fewer than 200 events, or any year from 1994 to
  2025 has fewer than 3.

## Trade

Auctions at most 5 calendar days apart are one event. Buy at the close on the day of the last one (auctions end at 1pm New York time), sell five sessions
later at the close. 1993-11 to 2025-09, whole windows only. Buys only. Round trip cost 0.04%.

## Primary test

Net return per event minus the average net 5-session window of the bond in the same calendar year; 10,000 placebo sets draw a random window starting on a
non-event day of that year (seed 20261225). **Pass (all):** mean excess > 0 with Newey-West t >= 3.0 (3 lags); placebo p < 0.01; 95% CI from resampling years
above 0; own mean net > 0; own mean net > 0 on TLT since 2016; at least 200 events. The same-year baseline stands in for rule 11's factor alpha, as in
REBAL1. t from 1.5 to 3 with own mean > 0 is a rule 19 near miss.

One run. A pass or near miss goes to Amit as a proposal; nothing trades without his yes.

## Reported alongside (decides nothing)

1993-2009, 2010-2025, 2015 on; by year; events by which auctions they hold; the bond's average move in the five sessions before the auction's close, where the
mechanism predicts a loss; the deflated Sharpe with 251 trials.

## Result (2026-12-24, run 51615170911; count 236, 251 with phase 1): NEAR-MISS by the letter of rule 19, dead since 2010

Data check passed (five-day correlation with TLT 0.977; 288 events, at least 4 in every year from 1994).

| | n | own net per trade | excess | NW t | wins |
|---|---|---|---|---|---|
| Primary, 1993-11 to 2025-09 | 288 | +0.21% | +0.17% | **1.51** (3 needed) | 53% |
| 1993-2009 | 98 | +0.57% | +0.50% | 2.29 | 63% |
| 2010-2025 | 190 | +0.03% | +0.00% | 0.00 | 48% |
| TLT, 2016 on | 118 | **-0.23%** | -0.20% | -1.26 | 43% |

Placebo p 0.033; CI -0.02% to +0.38%; deflated Sharpe 0.11. Four of the conditions fail: t, placebo, CI and the real fund since 2016. In the five sessions up to the
auction the bond did fall (-0.20% against a usual +0.09%), as the mechanism says; the recovery after it is what stopped.

**What it means.** The published effect shows up in the years it was published on and not after 2009. Recommendation to Amit: no paper book.
