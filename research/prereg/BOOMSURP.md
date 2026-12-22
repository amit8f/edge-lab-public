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
