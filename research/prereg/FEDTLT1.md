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
