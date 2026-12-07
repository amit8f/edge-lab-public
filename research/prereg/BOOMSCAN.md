# BOOM-SCAN: an intraday short scanner on BOOM1's picks, top 3 a day (main track)

Registered 2026-12-07, before any BOOM-SCAN number exists. Source: Amit, 2026-12-07: "the boom1 + boom short should
constently update to find short opportunity tops 3 a day", then the decision card "Build the scanner" (new model on
mid-session data, history test first). One idea: count 215 -> 216 (231 with phase 1).

Why: BOOM-SHORT and BOOM-ALL decide once, before the open, from pre-open data. A scanner that looks again during the
session can wait for a pick to show weakness before shorting it. Known before this registration (so the prior is
low, about 15%): BOOM picks drift down from open to close (BOOM2 diagnosis, median -0.9%), but every fast or
intraday direction rule on them so far lost to costs (DIR-BRKT, DIR-SSTOP, DIR-AGE, DIR-FLOW, DIR-OFI, FAST1,
SHORT-FAST); costs here are about 0.5% a round trip plus borrow.

Mechanism (rule 10). 1. Counterparty: late buyers chasing a jumpy stock that has started to fail. 2. A fund could
do it but the names are small. 3. Costs eat most of the move; the test decides.

## Rules (fixed now)

- **Universe:** BOOM1's top 20 picks of each session (BOOM2's walk-forward picks and stored minute paths, raw SIP
  1-minute bars), sessions 2019-01 to 2025-09. Nothing from 2025-10-01 on.
- **Checkpoints:** every 10 minutes from 9:40 to 14:00 ET (27 a day). Inputs at checkpoint c use only bars that
  started before c. Entry: the open of the bar that starts at c (no bar at c: no entry for that stock then).
- **Inputs at c:** return from the open, the opening gap (open / previous close - 1), returns over the last 10 and
  30 minutes, distance from the high and from the low since the open, range so far (high / low - 1), realized
  volatility of 1-minute returns since the open, minutes since the open, whether +8% or -8% from the open was
  already touched; plus BOOM1's pre-open score, the pre-market gap and BOOM1's 73 daily inputs.
- **Target:** the short trade's net from the entry: exit at whichever of entry x 1.08 (stop) or entry x 0.92
  (target) is touched first in later bars, else the session's close; NX3's cost model (borrow 1 day).
- **Model:** LightGBM regressor (500 trees, 31 leaves, learning rate 0.03, seed 20261207), trained on 2019-2022
  checkpoints. Frozen after training; not refitted.
- **Rule:** each day, checkpoints in time order; a stock not yet traded that day whose prediction is at or above the
  cut is shorted, highest prediction first, at most 3 shorts a day and once per stock.
- **Cut, chosen on 2023 only:** the 2019-2022 model's prediction quantile q in {0.90, 0.95, 0.98, 0.99} of all 2023
  checkpoint rows, the q with the highest mean net per trade among those with 100+ trades in 2023 (ties: the
  higher q). The cut is that number, fixed.
- **Control:** each day, as many random (stock, checkpoint) pairs from the same day's rows as the rule took,
  shorted the same way, seed 20261207.

## Primary test (one look, 2024-01 to 2025-09)

Passes if all hold: 100+ shorts; mean net per trade > 0 after costs; the book's daily P&L (no-trade days as 0)
has NW (5 lags) t >= 2; the mean of (rule minus control) per day > 0.

Near miss (rule PR #65): mean net > 0 and t >= 1.5. Pass or near miss: a $5,000 ledger book BOOM-SCAN (no orders,
$500 a short, at most 3 a day, easy-to-borrow only) scanning live IEX 1-minute bars every 10 minutes, on the
dashboard's Live tab, judged forward at 100 trades (net > 0, NW t >= 2, beats its random control). Fail: written
up, no book.

Exploratory (not deciding): the long side of the same model (buy at the lowest predictions), each q, by year,
by checkpoint hour.

## Note on live data

History uses SIP bars; the live book would use IEX real-time bars for the inputs (SIP is 16 minutes delayed on the
free plan), as NX3 does. That difference is accepted now and checked in the forward book's weekly review.

## Amendment 1 (2026-12-07, before any BOOM-SCAN number exists)

Build details: costs are NX3's cost model at the pick's session open price (one cost per pick-day, not per
checkpoint entry price); a short whose first touching bar reaches both barriers is ambiguous and dropped, as in
BOOM2; the long side (exploratory) uses the same barriers mirrored (+8% target, -8% stop).
