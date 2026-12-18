# MKTMOM1: ride the market's morning direction in high-beta stocks at the end of the day (idea 222 / 237 with phase 1)

Registered 2026-12-18, before any result exists, under the scoring lock (LOCK1, version in eval/LOCK.json).
Source: lab finding (research lab stage 1-2 scan, /mnt/project-files/lab/nonews-movers-scan-2026-12-18.md): 61% of
the 8% movers NX3's news feed never saw fell on market-wide one-direction days. Amit, 2026-12-18 ("register the
stuff"). Literature: Gao, Han, Li and Zhou, "Market intraday momentum" (JFE 2018): the S&P 500's first half-hour
return (from the previous close) predicts its last half-hour return; later papers report the effect weaker after
costs and stronger on volatile days.

**Question.** Does the sign of SPY's return from the previous close to 10:00 ET predict the 15:30-16:00 return of
the most market-sensitive liquid stocks, enough to pay costs?

**Universe (point in time).** Stocks with raw previous close >= $5 and 20-day median dollar volume >= $5M (the lab's
"main" tier), from Alpaca SIP daily bars (adjustment=all for returns, raw for price and dollar volume), delisted
names kept, a > 15-calendar-day gap ends a series.

**Basket.** Each day, the 20 stocks with the highest beta to SPY over the previous 60 sessions (daily returns,
>= 50 observations, data up to the previous close only). Equal weight.

**Signal and trade.** r1 = SPY 10:00 ET price (close of the 9:59 one-minute bar, adjustment=all) / previous close - 1.
Side = sign(r1) (no threshold, nothing fit). Enter every basket stock at the open of the 15:30 one-minute bar, exit at
the close of the 15:59 bar, buy if r1 > 0 and short if r1 < 0. Days with r1 = 0 or a missing SPY bar are skipped.
Costs: the main track's round trip (0.20%, config/risk.yaml) on every stock-trade; shorts also pay borrow at the main
rate pro rata (one day). Stocks without both bars are dropped from that day's basket (logged).

**Data period.** 2019-01-02 to 2025-09-30, one look. The Phase 2 holdout (from 2025-10-01) stays untouched; nothing
is tuned, so there is no separate choice period.

**Primary test (one look).** Daily net return of the basket (mean of its stocks, after costs), against a same-day
random control: the same basket with a random side per day (seed 222). Pass = all of: mean daily net > 0, Newey-West
t (5 lags) of the daily net >= 3, day-bootstrap 95% CI of the mean daily net > 0 (2,000 draws), mean daily net minus
the random control's > 0 with NW t >= 2, and at least 4 of the 7 calendar years with positive mean net.

**Exploratory (labelled in advance).** The same trade on SPY alone (0.02% round trip); |r1| >= 0.5% days only; up vs
down days; including the previous day's last half hour in r1; 10:30 signal; basket of 50; per-year results; 2025
alone; on the lab's forward window (Oct 26 - Dec 2026, descriptive, labelled replay).

**Prediction (written first).** The effect is published and has been in many backtests since 2018, so much of it is
likely arbitraged away; a 0.20% round trip on a 30-minute hold is a heavy cost. P(pass) about 0.15. A near miss
(mean > 0, t >= 2) may go to a forward shadow book only with Amit's OK.

**If it passes.** A forward paper shadow book (no real money), only after Amit's approval, per his 2026-12-17 rule.

## Clarification 2026-12-18 (before any run; how the data is put together)

The stock universe comes from W1's daily cache (tracks/news/w1_data.py): every common stock named in SEC's insider
data sets, point-in-time ticker map, delisted names kept, raw OHLCV plus all-adjusted close, dv20 and >15-day series
breaks already applied. Betas use all-adjusted daily closes; the price and dollar-volume screens use the previous
row's raw close and dv20. SPY's daily closes come from Alpaca (all-adjusted for betas, raw for r1's previous close).
One-minute bars are raw (same-day prices, no split inside a session). Early-close sessions have no 15:30 bar and drop
out. Code: tracks/main/mktmom1_study.py, workflow mktmom1.yml (basket, minutes, test).

## Clarification 2026-12-18 (before any result; data logistics only)

W1's daily cache had been evicted from GitHub's cache store, so the study rebuilds the same daily bars with W1's own
builder (`tracks/news/w1_data.stage_bars`, unchanged) into its own cache. Same universe and rules as the first
clarification; nothing about the test changes.
