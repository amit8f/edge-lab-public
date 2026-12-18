# REACT1: which 8% moves are worth reacting to? (idea 223 / 238 with phase 1)

Registered 2026-12-18, before any data is pulled, under the scoring lock (LOCK1). Source: Amit, 2026-12-18 (card
"Reactive boom filters"; his 2026-12-17 rule: boom has a predictive and a reactive track, reactive first, judged
with realistic entry, detection delay, liquidity and costs). Lab finding (OPPS1): entering 5 minutes after an 8%
touch and holding to the close lost 0.41% per trade after costs (Oct 26 - Dec 16 2026, 43% winners).

**Question.** Can information known at entry pick out the 8% intraday moves that keep going (or reverse) enough to
pay costs?

**Events.** Every session 2019-01-02 to 2025-09-30. Stocks from W1's daily bars (every common stock in SEC's
insider data sets, delisted kept), in the lab's main tier (previous raw close >= $5, previous 20-day median dollar
volume >= $5M) or penny tier ($1-5, >= $1M), whose regular-session high or low reaches 8% from the previous raw close.
Days where the adjusted/raw price ratio changes (split or dividend adjustment) are dropped. From one-minute SIP raw
bars (9:30-16:00): the first 8% touch (lab/movers.py `touch`, first direction wins). Touches after 15:00 are
dropped (too little time left).

**Entry and exit.** Detection delay 5 minutes: enter at the open of the bar starting 6 minutes after the touch bar
starts (the touch is known when its bar ends). Exit at the 15:59 bar's close. No entry bar within 10 minutes = no
trade (halts, no liquidity). Costs: the project's cost model (adaptive/costs.py via NX3's `cost_frac`: main spread
at $5+, penny spread below, fees, borrow for shorts), $500 position.

**Inputs (known at entry).** tier, log price, log dv20, move direction, minutes from 9:30 to the touch, opening gap
(signed with the move), move from the open to the touch (signed), volume traded until the touch over the 20-day
average daily volume, SPY return from its previous close to the touch (signed with the move), the stock's previous
day return (signed), 20-day volatility of daily returns, minutes from touch to entry price change (entry vs touch
price, signed).

**Model.** LightGBM regression, fixed settings (400 trees, learning rate 0.03, 31 leaves, min 200 rows per leaf,
seed 223), target = the gross return from entry to close in the move's direction. Fit on 2019-2022 events only.
Trade rule: continue with the move when prediction - cost >= cut, fade it when -prediction - cost >= cut.
Choice year 2023: cut from {0, 0.25%, 0.5%, 1%, 2%}, the one with the best mean net per trade among cuts with
>= 100 trades in 2023 (ties: the larger cut). The model is not refit.

**Primary test (one look, 2024-01-02 to 2025-09-30).** Daily mean net of all qualifying trades (no cap; the
six-slot cap is exploratory). Pass = all of: >= 100 trades; mean daily net > 0 with Newey-West t (5 lags) >= 3;
day-bootstrap 95% CI > 0 (2,000 draws); beats a same-day random control (the same number of that day's events,
picked at random, traded in the move's direction) by mean > 0 with NW t >= 2; 2024 and 2025 each positive.

**Exploratory (labelled in advance).** Naive continuation on every event (history version of the lab's -0.41%);
1-minute delay; main tier only; penny only; up vs down moves; first six a day by touch time; fade-only and
continue-only trades; feature importance.

**Prediction (written first).** Penny round-trip costs are large and the lab's naive version loses; most published
intraday continuation edges are small. P(pass) about 0.15. A near miss (mean > 0, t >= 2) can only go to a forward
paper book with Amit's approval.

## Clarification 2026-12-18 (before any data; how it is built)

Daily bars come from MKTMOM1's rebuilt copy of W1's daily cache (same builder, `tracks/news/w1_data.stage_bars`).
The previous-day return and 20-day volatility use all-adjusted closes up to the previous session. Code:
`tracks/main/react1_study.py`, workflow `react1.yml` (events, minutes, fit, test).
