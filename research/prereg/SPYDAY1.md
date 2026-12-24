# SPYDAY1: follow SPY when it leaves its normal range for the time of day, always out by the close (idea 231 / 246 with phase 1)

Registered 2026-12-24, before any result exists, under the scoring lock (LOCK1). Track: main. A historical screen
(PROTOCOL rules 4 and 12): it can only reject. Source: Amit, 2026-12-24 ("what else can we do something to do day
trading?"). Published as Zarattini, Aziz and Barbon, "Beat the Market: An Effective Intraday Momentum Strategy for
S&P500 ETF (SPY)" (2024).

**Question.** Does the paper's final rule, run on one very cheap fund, still make money after a small account's costs?

**Why this one.** More than 20 same-day ideas here lost, mostly because jumpy single stocks cost 0.2-0.6% a round trip.
SPY costs a few hundredths of a percent, so cost alone doesn't rule it out.

**Mechanism (rule 10).** Other side: option dealers and leveraged funds that must buy after rises and sell after falls
before the close, and people who fade big moves. They accept it because hedging isn't optional. A $1B fund can trade it
too, so there is no small-account advantage: the only reason it could remain is risk. Published 2024; expect decay.

**What is already known (disclosed).** The paper claims 9.7% a year and Sharpe 1.24 at normal size for May 2007 to
April 2024, after $0.0045 a share. An independent copy (github.com/codecat-ops/zarattini-2024-momentum-spy) found
yearly Sharpe 1.4 to 2.0 for 2020-2024, then -4.9% in 2025 and -12.9% in 2026 up to July. Those last two reach into our
holdout: they were read on a public page, not computed here, and nothing in this plan was picked from them. Our own
earlier tests of nearby rules failed: MKTMOM1 and the opening-range benchmark in CH.

**Data.** Alpaca one-minute SIP bars for SPY, raw prices, 2016-01-04 to 2025-09-30, regular session only, session hours
from Alpaca's calendar. Zero-volume bars dropped; a missing minute takes the last price. The first 14 sessions only feed
the range. Daily all-adjusted SPY closes for the buy-and-hold comparison. The holdout (from 2025-10-01) is not requested.

**Rule (the paper's "current band + VWAP" version; nothing fitted).**
- Normal range at clock time T: the mean over the previous 14 sessions of |price at T / that day's open - 1|.
- Upper line = max(today's open, yesterday's close) x (1 + range). Lower line = min(of the same) x (1 - range).
- Checks at 10:00, 10:30, ... 15:30 only, on the close of the minute that just ended.
- Flat and price above both the upper line and the day's VWAP: buy. Below both the lower line and VWAP: short.
- Holding a buy: sell once the price is under the higher of the upper line and VWAP. A short mirrors this. A new trade
  the other way may open at the same check.
- Orders fill at the open of the second minute after the check (one full minute of delay). All out at the session's last price.
- Size: 100% of the account at the day's open. No leverage.

**Costs.** 0.01% a side: $0.50 on a $5,000 order, for the spread and a small commission. This replaces the main track's
0.20% round trip, which is for single stocks. No borrow fee: shorts never stay overnight.

**Pipeline check (rule 14), first.** July 2020 to December 2024 with the paper's own settings (size targeting 2% daily
swing, up to 4x; $0.0045 a share; no delay) must give Sharpe >= 1.0 and 1.3 to 2.3 trades a day. Otherwise the study
stops and no other number is computed.

**Primary test (one look).** Daily net return over all sessions, zero on days without a trade. Pass = all of:
1. mean > 0, Newey-West t (5 lags) >= 3 and day-bootstrap 95% interval above 0 (2,000 draws, seed 231);
2. better than the same trades with a random side (mean of 200 draws a day, same times and costs), t >= 2;
3. monthly alpha on the Fama-French five factors plus momentum > 0 with t >= 2 (3 lags);
4. mean > 0 in 2021-01 to 2025-09 on its own, because a published rule has to have survived.

**Near miss (rule 19).** Condition 2 with t >= 1.5, own mean > 0, and the hand check passed. Any paper book needs
Amit's yes.

**Reported, no rule.** Growth a year, largest fall and growth after 25% tax against holding SPY; per year; longs and
shorts; costs of 0.003%, 0.02% and 0.04% a side; no delay; the version sized to 2% swing at up to 2x and 4x; the same
rule on QQQ; deflated Sharpe with 246 trials.

**Prediction (written first).** P(pass) about 0.12. Most likely: positive before costs, weaker since 2023, and far
behind holding SPY after tax.

**If it passes.** A decision card for Amit on a paper book, with the copy's 2025-2026 losses stated beside it.
**If it fails.** Closed: no search over lookbacks, check times or stops on the same data (rule 23).

## Amendment 1 (2026-12-24, after the pipeline check ran and before any other number exists)

Run 51541724663 stopped at the pipeline check: Sharpe 1.90 (1.0 needed), but 0.88 trades a day against the 1.3 to 2.3 set above. Nothing
else was computed. The range was my mistake, not the pipeline's: I took it from the paper's "1.8 trades a day" (7,668 trades). The
independent copy, which counts a buy and its sale as one trade as we do, reports 477 trades for the same rule on S&P 500 futures from
2024-05-30 to 2026-07-10, about 530 sessions, so 0.9 a day. That page was read before this plan was written and should have set the range;
the paper most likely counts the two sides separately.

The check now needs 0.7 to 1.2 round trips a day, and Sharpe >= 1.0 as before. No other rule changes. Disclosed: this is a tolerance changed
after a check failed, and the check's Sharpe (the leveraged, no-delay, near-free version for 2020-2024) has now been seen. It matches what
the copy had already published (1.4 to 2.0 a year), so it adds little about the primary test, which is unchanged.
The first run's file is kept as `results/SPYDAY1/SPYDAY1_check_run1.json`.

## Result (2026-12-24, run 51542220381; count 231, 246 with phase 1): fails the screen, numbers of a near miss

Pipeline check passed (Sharpe 1.90, 0.88 trades a day). 2,436 sessions, 2,151 trades, 2016-01 to 2025-09:

| | book | holding SPY |
|---|---|---|
| growth a year after costs | 2.0% | 15.6% |
| after 25% tax | 1.4% | 13.2% |
| largest fall | 15.2% | 33.8% |
| Sharpe | 0.33 | 0.91 |

1. Net +0.009% a day, NW t **1.12** (3 needed), 95% interval -0.008% to +0.026%: fails. 2. Better than random sides, t 3.44: passes.
3. Factor alpha +0.29% a month, t 1.59 (2 needed): fails. 4. Positive since 2021 (+0.017% a day, t 1.68): passes.

- The direction is real but tiny: +0.030% a trade before costs, against 0.02% to get in and out. At the paper's cost level (0.003% a side) it makes
  5.2% a year (t 2.72); at 0.02% a side it loses 2.5% a year.
- 37% of trades beat their cost. Without the best 5% the average trade is -0.04% before costs.
- By year: 2018 +18.9% and 2022 +13.0% carry it; 2016, 2017, 2019, 2024 and 2025 lost.
- Leverage doesn't help: 3.7% a year at up to 2x, 3.2% at up to 4x. (Their largest fall is blank in the file: the first session has no size, a
  reporting slip fixed in the code afterwards.)
- **QQQ, a reported line with no rule:** 7.3% a year, largest fall 11.3%, t 3.03. It was one of ten reported versions, so it is a hint and
  not a result. A QQQ version would be a new counted idea tested only on new data (rule 23).

The rule 19 numbers hold (t 3.44 against random, own mean above zero), but the hand check wasn't done, because a paper book of the
SPY version isn't proposed: T-bills paid more than 2.0% a year over the same period with no risk. The prediction was right.
