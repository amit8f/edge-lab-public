# PEAD-MICRO: earnings drift in $1-5 stocks

Registered 2026-11-28, before any PEAD-MICRO number is computed. Source: Amit, 2026-11-28 ("with this weeks research
register what you think is worth registering"); research scan 2026-11-28 (/mnt/project-files/research-scan/2026-11-28.md):
Subrahmanyam 2025, "Keeping it Simple" (SSRN 5930255): the earnings-drift factor is t 2.18 with all US stocks
2001-2024 but t 1.43 without microcaps, so what drift is left lives in the smallest stocks. Bernard and Thomas (1989)
for the standardized surprise. One idea: count 205 -> 206 (221 with phase 1). Penny track.

## Data (free, point in time)

- Quarterly EPS: SEC XBRL company facts (EarningsPerShareDiluted, else EarningsPerShareBasic), 3-month periods only,
  each value dated by its FILED date (10-Q or 10-K). A Q4 value exists only when a filing reports a 3-month Q4
  figure; quarters without one are skipped, not derived.
- Prices: Alpaca daily bars, SIP, adjustment=all for returns and raw for the price and dollar-volume screens.
- Universe: the penny track's: $1-5 at the previous close, $1M+ average daily dollar volume over 20 days, US common
  stock, delisted names kept.

## Rule

- SUE = (EPS this quarter - EPS same quarter a year earlier) / standard deviation of that difference over the 8
  previous quarters (at least 4).
- Event day = the first session that opens after the filing is public (filed date + 1 session; filings dated today
  are known by tonight's 10pm run).
- Buy at that session's open the events whose SUE is in the top tenth of all events filed in the previous 90
  calendar days (a trailing cut, nothing fitted on outcomes). Hold 20 sessions, sell at the close.
- Long only: the real account can't short, and penny shorts often can't be borrowed.

## Primary test (one look, label dates 2016-01 to 2025-09; nothing before is used except to build SUE)

Project screen gates: mean net per trade > 0 after the penny cost (2% round trip, config/risk.yaml), monthly-clustered
t >= 3, month-block bootstrap 95% lower bound > 0, alpha t >= 2 against Ken French's 5 factors + momentum on the
daily book, at least 300 trades, and beats 5 same-day random universe stocks per event (same entry and hold).

Reported, no rule: bottom tenth (what a short would have made), top tenth at hold 5 and 60 sessions, by year, $1-2
vs $2-5, events from 10-K vs 10-Q filings, drift on days 0-1 vs 2-20.

## Known weak spots

The filing date can be weeks after the earnings press release (8-K), so part of the reaction is missed and this
tests drift after the filing, which is conservative. Microcap drift is exactly where spreads are widest, so the 2%
cost may still be too low; the 2x-cost result is reported.

Prediction (chance of a pass): 0.15.
