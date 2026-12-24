# QQQDAY1: SPYDAY1's day-trading rule on QQQ, paper only (idea 232 / 247 with phase 1)

Registered 2026-12-24, before any forward number. Track: main. Forward only. Source: a reported line of SPYDAY1 (QQQ: 7.3% a year
after costs, largest fall 11.3%, NW t 3.03, 2016-01 to 2025-09). That line was one of about ten versions printed, so history can't test it
(PROTOCOL rule 23). Amit approved the paper book on 2026-12-24 (card "Watch the QQQ day-trading rule on paper from January?", "Watch it").

**Mechanism.** SPYDAY1's: dealers and leveraged funds must trade with the day's move before the close. QQQ moves more than SPY for the same
cost per trade, so the same effect has more room. No small-account advantage; expect decay. Public copies of the SPY version lost money in 2025 and
in 2026 up to July.

**Rule.** `prereg/SPYDAY1.md`, unchanged, on QQQ: the same normal range (14 sessions), lines, VWAP, half-hour checks from 10:00 to 15:30, one
full minute of delay, out at the session's last price, 100% of the account at the day's open, no leverage, 0.01% a side.

**Book.** Ledger only, no orders. $5,000, compounded, from the session of 2027-01-04. `tracks/main/qqqday_live.py` runs after each close in
`rebal1-live.yml` and replays the finished session from Alpaca's one-minute SIP bars (raw) with SPYDAY1's own functions; state in `qqqday/` on
`state-rebal1`. So the trades are worked out after the close, never sent or timed live. That is fair only because nothing in the
rule can be changed afterwards; the one-minute delay stands in for a real order. Each session is logged once. A session whose bars are still
missing five calendar days later is logged as missed and earns zero.

**Compared with** the same trades with a random side (whose expected net is minus the costs), T-bills (BIL) and holding QQQ, both with dividends.

**Verdict, read once after 1,000 sessions (about the end of 2030).** Passes if the daily net's Newey-West t (5 lags) >= 2.0, growth is above
BIL's, and net minus the random side has t >= 2.0. At history's rate the expected t is about 1.9, so a real effect of that size would
pass a bit less than half the time. Each December the running numbers are reported and decide nothing.

**Stops early** if the book is more than 20% below its peak (history's worst was 11.3%), or if its average net is zero or below after 500 sessions.

Rule 9 is unchanged: no real money without Amit's written sign-off in PROTOCOL.md.

**Prediction (written first).** 35% that it's ahead of T-bills after three years; 20% that it passes.
