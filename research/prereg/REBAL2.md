# REBAL2: the month-end rule on European, Japanese and Asia-Pacific stocks (main track)

Registered 2026-12-24, before any REBAL2 return was computed. Source: REBAL1 (idea 226, the only slow rule that passed its history test); Amit,
2026-12-24 ("do all of them"). Count 234 -> 235 (250 with phase 1).

## Question

REBAL1 buys whichever of US stocks and long Treasuries lagged this month, five sessions before the month ends. Does the same buying pressure show up in
stocks outside the US, which REBAL1 never looked at?

## Mechanism (PROTOCOL rule 10)

The same as REBAL1: funds with fixed weights buy what fell, near month end, whatever the price. Global funds do this in every region. **Counterparty:** those
funds. **Why it might not be there:** foreign funds may rebalance on other dates, and against their own bonds, not US ones. Prediction written now: 25% that it passes.

**What this can't show.** World stock markets move together, so months when US stocks lagged the bond overlap with months when these regions did. This is
partly a repeat of REBAL1, not a separate proof. The split by whether REBAL1 was in stocks that month is reported for that reason. WIDETREND1 used the same
regional series for monthly trends; no month-end return has been looked at.

## Data

- Stocks: Ken French's daily total returns in dollars for Europe, Japan and Asia-Pacific without Japan (Mkt-RF + RF), moved onto US trading days.
- Bond: the 20-year par Treasury from FRED's DGS20, as in REBAL1. US stocks: French's US market, used only for the comparisons.
- Real funds, 2016 on: VGK, EWJ, EPP, TLT, SPY (Alpaca SIP, adjustment=all).
- Data check before any event return; the run stops if a five-day correlation with its fund is below 0.85.

## Trade

Every whole month from 1993-11 to 2025-09: compare each region's total return with the bond's from last month's close to the close of trading day
min(15, N - 6). At the close of day N - 5, buy in equal parts every region that lagged the bond; sell at the close of day N. No trade when none lagged.
Buys only. Round trip cost 0.10%.

## Primary test

One number per month: the net return averaged over that month's regions, minus the average net 5-session window of the same regions in the same calendar
year. 10,000 placebo sets hold the same regions over a random window that starts on a non-event day of that year (seed 20261224). **Pass (all):** mean excess
> 0 with Newey-West t >= 3.0 (3 lags); placebo p < 0.01; 95% CI from resampling years above 0; own mean net > 0; own mean net > 0 on the real funds since
2016; at least 150 months. As in REBAL1, the same-asset, same-year baseline stands in for rule 11's factor alpha. t from 1.5 to 3 with own mean > 0 is a
rule 19 near miss.

One run. A pass or near miss goes to Amit as a proposal; nothing trades without his yes.

## Reported alongside (decides nothing)

Each region alone; 1993-2009, 2010-2025, 2015 on; by year; months when REBAL1 was in stocks and months when it wasn't; the gain over US stocks held on the
same days; the regions that led the bond instead; the deflated Sharpe with 250 trials.

## Result (2026-12-24, run 51615166415; count 235, 250 with phase 1): NEAR-MISS (rule 19)

Data check passed (five-day correlation: Europe 0.973, Pacific 0.928, Japan 0.853 against the 0.85 needed, bond 0.977). 383 months, a trade in 232.

| | n | own net per trade | excess | NW t | wins |
|---|---|---|---|---|---|
| Primary, 1993-11 to 2025-09 | 232 | +0.46% | +0.50% | **2.89** (3 needed) | 59% |
| Real funds, 2016 on | 53 | +0.14% | +0.09% | 0.28 | 62% |
| 1993-2009 | 134 | +0.57% | +0.63% | 2.54 | 58% |
| 2010-2025 | 98 | +0.32% | +0.32% | 1.44 | 60% |
| 2015 on | 64 | +0.03% | -0.01% | -0.04 | 55% |
| Months REBAL1 was in US stocks | 139 | +0.99% | +1.02% | 5.13 | 68% |
| Months it wasn't | 93 | -0.32% | -0.29% | -1.16 | 46% |

Placebo p 0.0009; CI +0.10% to +0.89%; deflated Sharpe 0.61. Only the t condition misses. Regions that led the bond instead: -0.07%, t -0.61.

**What it means.** It's REBAL1's bet again, not a second one. The regions pay only in months when US stocks also lagged the bond, and they earn 0.19 points
more than US stocks held on the same days, which could be luck (t 1.18). When they lag alone, buying them lost a little. Nothing is left since 2015.
Recommendation to Amit: no paper book.
