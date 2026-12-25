# FEDTLT1: hold long Treasuries only around Fed meetings (main track)

Registered 2026-12-25, before any FEDTLT1 number was computed on the test data. Source: Hillenbrand, "The Fed and the Secular Decline in Interest Rates" (Review of Financial
Studies, 2025), found in the 2026-12-24 research search Amit asked for. Count 237 -> 238 (253 with phase 1).

**Seen before (disclosed).** An earlier project report showed TLT up 0.58% on Fed statement days in 2019-21 and 0.77% in 2022-23. That is part of why this idea was picked, so the
test also has to hold without 2019-2023. The paper's sample starts in 1989 and covers most of the years here, so the idea was found on the same history. I haven't read the full
paper: the abstract, a Quantpedia summary and a Swedish central bank note from 2024, which gives the window as the day before, the day of and the day after each meeting.

## Mechanism (PROTOCOL rule 10)

The paper finds that the whole fall in long Treasury yields since 1989 came in three-day windows around Fed meetings. Two readings: the
Fed kept teaching the market that rates would stay lower, or investors are paid for holding bonds through the news. **Counterparty:** nobody is forced to sell, which is a
weakness. **Decay:** if the first reading is right it ends when rates stop falling, and they rose in 2020-23. Prediction written now: 15% that it passes.

## Data

- Meetings: the last day of every scheduled Fed meeting. 1994 to 2018 from the Fed's yearly history pages; 2019 on from `research/macro_dates_*.csv`. Conference calls and
  unscheduled meetings are left out. The dates are published a year ahead, so nothing is known early.
- Bond: the 20-year par Treasury from FRED's DGS20 as in REBAL1; TLT (Alpaca SIP, adjustment=all) from 2016.
- Data check; the run stops if it fails: exactly 8 meetings in every year from 1994 to 2018, at least 7 in 2019-2024 and 6 by September 2025, every one on a trading day; five-day
  correlation of the made-up bond with TLT >= 0.95.

## Trade

Buy at the close two sessions before the meeting's last day, sell at the close one session after it: three sessions. 1994-02 to 2025-09, about 250 trades. Buys only.
Round trip cost 0.04%.

## Primary test (one run)

Net return per trade minus the bond's average net 3-session window that calendar year; 10,000 placebo sets draw windows starting on other days of the year (seed 20261226).
**Pass (all):** mean excess > 0 with Newey-West t >= 3.0 (3 lags); placebo p < 0.01; 95% interval from resampling years above 0; own mean net > 0; own mean net > 0 on TLT since
2016; at least 200 events; **and without 2019-2023, excess t >= 2 and own mean net > 0.** The same-year baseline stands in for rule 11's factor alpha, as in REBAL1. t from 1.5
to 3 with own mean > 0 and the last condition's own mean > 0 is a rule 19 near miss. One run. A pass or near miss goes to Amit as a proposal.

## Reported alongside (decides nothing)

1994-2009, 2010 on, 2015 on, 2022 on (years of rising or high rates); by year; each of the three sessions alone; trades outside REBAL1's last five sessions; the deflated Sharpe, 253 trials.

## Amendment 1, 2026-12-25 (no return had been computed)

Run 51698567501 stopped at the data check: 9 meetings in 2003. The Fed's page lists "September 15 Meeting" and "September 16 Meeting" separately. The 15th was an extra session with
no statement of its own; the 16th is the regular meeting. When the page lists meetings on two days in a row, only the later one counts. Nothing else changes.

## Result (2026-12-25, run 51698904506, registered in commit a3cb8bf82 before the run): NEAR-MISS (rule 19)

| | n | own net a trade | excess over that year's usual window | NW t | wins |
|---|---|---|---|---|---|
| Primary, 1994-02 to 2025-09 | 253 | +0.29% | +0.27% | 2.83 (3 needed) | 57% |
| Without 2019-2023 | 214 | +0.26% | +0.22% | 2.15 (2 needed) | 55% |
| TLT, 2016 to 2025-09 | 77 | +0.48% | +0.51% | 2.74 | 66% |

Placebo p 0.0002; 95% interval +0.07% to +0.48%. Every condition holds except t >= 3. Deflated Sharpe with 253 trials: 0.53.

Reported alongside: 1994-2009 +0.20% excess (t 1.90), 2010-2025 +0.34% (t 2.16), 2015-2025 +0.45% (t 3.11), 2022-2025 +0.58% (t 1.92, 30 trades), so it didn't stop when rates rose.
The three sessions earn about the same (0.14%, 0.10%, 0.09%, against 0.02% on a usual day). Outside REBAL1's last five sessions of a month: +0.31% (t 2.21, 159 trades).
Worst trade -3.7%.

**What it means.** It's the only one of today's ideas that adds something REBAL1 doesn't have. Eight trades a year at about 0.3% to 0.5% is $120 to $190 a year on $5,000, and most of these years are inside the
paper's own sample. A paper book needs Amit's yes.

**Note from V9 (2026-12-25):** the luckiest of 242 worthless calendar rules typically reaches t 2.96. So 2.83 doesn't stand out by itself; what speaks for FEDTLT1 is that the rule was published beforehand, it didn't fade, and it holds on
the real fund.

## Amendment 2 (2026-12-25, before any forward trade): the paper book

Amit approved it on 2026-12-25 (card "Start two new paper books in January?", "Both"). Ledger only: no orders. `tracks/main/fedtlt_live.py`, run after each close by `rebal1-live.yml`,
state in `fedtlt/` on `state-rebal1`.

- The rule above, unchanged, on TLT (Alpaca SIP, adjustment=all): $5,000 a trade, not compounded, 0.04% round trip, bought and sold at the official daily closes. First trade: the
  January 26-27 2027 meeting, bought at the close of Monday January 25 and sold at the close of Thursday January 28.
- Meetings: `tracks/main/fed_meetings.txt`, the last day of each one on the Fed's calendar page (read 2026-12-25: all of 2027 and January 2028). The Fed calls each date tentative until the
  meeting before it, so a moved date is corrected in that file before the trade is logged. The job fails, which sends an alert, once the last listed meeting is less than 60 days away.
- Each trade's days (`fed_plan`) are logged from three sessions before the buy. A plan logged after 4pm ET on its buy day is marked missed and never traded. A missing close also
  marks it missed. Emergency meetings are never traded.
- Control, logged with each result (`fed_settle`): the mean net of all 3-session windows of TLT over the 252 sessions up to the buy close. (The history test's same-year mean needs the
  year's future.)
- **Verdict, read once at 48 trades (about the end of 2032):** passes if the mean of net minus control has a Newey-West t >= 2.0 (3 lags) and own mean net > 0. History's rates give an expected
  t of about 1.2 (all years) to 2.2 (TLT since 2016), so a real effect could well fail. Each December the running numbers are reported and decide nothing.
- Stops early only if the book is more than $1,000 (20%) below its peak; the history's worst fall, trades added up, was 17%.
- Rule 9 is unchanged: no real money without Amit's written sign-off in PROTOCOL.md.
