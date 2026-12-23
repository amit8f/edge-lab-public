# BOOM-SURPRISE: find stocks about to make a move that is big for them (step 1, filter only)

Registered 2026-12-22, before any BOOM-SURPRISE number is computed. Source: Amit, 2026-12-22 ("can we make it better
finding stocks that have high probability that they will explode"). One idea. Phase-2 count 224 -> 225 (phase 1 +
phase 2 = 240).

**What was seen first.** BOOM1's history and live hit rate (55% and 54%). Over its first 24 live lists, 480 picks were
only 159 stocks and 48% of a day's list repeated the day before: it mostly finds stocks that always swing. BOOM1's test
years have been looked at many times, so this history can only reject (rule 4).

## Question

Can a model name, before the open, stocks whose next session is unusually big for that stock?

## Rules

BOOM1's stock-days, 73 inputs, CatBoost settings, yearly walk-forward (test years 2019 to 2025-09, 5-session purge, up
to 600,000 training rows) and top 20 a day, unchanged (`BOOM1.md`). Only the label changes:

- Surprise = the next session trades at least 8% above or below its open AND that distance is at least 2 times the
  stock's own average daily range (atr14 at the previous close, as a share of price).

Baselines on the same days: BOOM1 (its own label, same training rows), NEWS (most pre-open articles, ties by vol20),
VOL (vol20) and RANDOM.

## Primary test

Per day, the share of the 20 picks that are surprises. Passes if all hold:
1. at least 5 times the day's base rate on average;
2. model minus the better of BOOM1, NEWS and VOL (the one with the highest mean) > 0 with NW (5 lags) t >= 3;
3. at least 15% of picks are surprises, because a list that is right less often is no use to trade.

It makes no trades and claims no profit. A pass leads to step 2, direction and costs, as a separate counted idea.

## Reported, no rule

- Per-year rates, share of surprises that go up, 15%+ moves, plain 8% hit rate, in-sample rate beside the test rate.
- How often a day's list repeats the day before, and distinct stocks per 20 days, against BOOM1.
- Direction, exploratory: open-to-close move of picks with pre-open news, taken on the side of the news tone
  (sign of pre_lm_net), before costs. BOOM's direction has failed about ten tests, so no hope is claimed.
- Top 15 inputs.

## Prediction (written first)

Base rate near 1%. The model's picks about 8 to 12%, mostly on pre-open news, well above 5 times base and above every
baseline, but short of 15%. Probability it passes: about 0.25.

## Result (2026-12-22, run 51194497700): PASSED

1,695 test days from 2019 to September 2025, out of 5.39 million stock-days.

| List of 20 a day | Surprises | Any 8% move | Repeats from the day before | Different stocks per 20 days |
|---|---|---|---|---|
| Surprise model | 19.2% | 32.9% | 13% | 310 |
| BOOM1 | 12.3% | 54.9% | 44% | 168 |
| Most news | 10.6% | 20.7% | 12% | 307 |
| Most volatile | 2.8% | 36.4% | 89% | 51 |
| Random | 0.9% | 3.9% | 1% | 369 |

1. Lift over the day's base rate (0.95%): 20x (5x needed). Passed.
2. Model minus the best baseline (BOOM1): +6.9 points, NW t 18.1 (3 needed). Passed.
3. Share of picks that are surprises: 19.2% (15% needed). Passed. By year: 18.7, 16.1, 16.5, 15.8, 19.4, 24.6, 24.5%.

The prediction written first (8 to 12%, about a 25% chance of passing) was too low.

**Limits.**
- About four picks in five are not surprises.
- 51% of the surprises were up moves, so the list does not say which way. Exploratory: taking the news tone's side on
  picks with pre-open news made +0.13% a pick before costs (12,428 picks; daily mean +0.21%, NW t 2.8). That is before
  spreads, which are wide on these stocks, and it is no evidence of a profit.
- The in-sample rate is 28 to 37%, 1.7 times the test rate on average and above rule 21's limit of 2 in 2021 and 2022, so the
  model overfits; the figures above are all out of sample.
- As with BOOM1, the stocks are those that had a news event at some point up to 2025, so the pool is not fully point in
  time. The model and every baseline share it.
- These years were already used many times. Only a forward log can confirm it.

Next: a forward list needs Amit's yes. Direction after costs is a separate counted idea.

## Amendment 1 (2026-12-23): forward list, log only

Amit chose "Log it, no trades" on 2026-12-23. Written before any forward list exists. This confirms idea 225 on new days,
so the idea count does not change.

- **Model.** The study's 2025 fold (trained on stock-days before 2025, same rows, seed and settings), saved once in
  `models/boom_surp` and never retrained. It is saved only if its 2025 rate is within 2 points of the study's 24.5%.
- **Each morning**, inside BOOM-SHORT's job after BOOM-SHORT and BOOM-ALL have logged, on the same stocks and inputs:
  log the 20 highest scores, BOOM1's 20 and 20 random stocks (seeded by date). A list finished after 9:35 ET is missed.
- **After the close**, each stock's high and low against its open, from the raw daily SIP bar. Surprise is unchanged: 8%
  or more, and at least 2 times the atr14 logged that morning.
- **Verdict, once, at 60 settled days.** Confirmed if at least 15% of picks are surprises and the daily rate minus
  BOOM1's has mean > 0 with NW (5 lags) t >= 2. Otherwise it failed.
- **Also shown, no rule:** the random rate, plain 8% moves, and each pick's news tone and open-to-close move, kept for a
  separate direction idea.
- No trades, no orders, no change to any book. No profit is claimed.

Prediction: confirmed with probability 0.7. BOOM1's live rate matched its history (54% against 55%), but 60 days is short.
