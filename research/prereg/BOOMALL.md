# BOOM-ALL: every confident BOOM pick, long the most bullish and short the most bearish (main track)

Registered 2026-11-20, before any BOOM-ALL or D7 number exists. Source: Amit, 2026-11-20: "it always pick 20 and
stop ... not cap it and just let it pick but make it pick just the ones he is most confidence", then "both ... why
only short if we see that more % went up than down why not both? and just read the market and try and build an
agent or a model to try and predict the direction". Two ideas: count 176 -> 178 (193 with phase 1).

Why: BOOM-SHORT has made almost no trades since 2026-11-09. Live D6 scores sit near 0, so its fixed cut (-0.119)
is almost never reached. Live picks Nov 12-19: 56% moved 8%+, 21% touched +8% first, 38% touched -8% first
(`research/results/boom_live_picks.json`, a falling market). Known before this registration (BOOM2 history): long
BOOM picks lost after costs in every D6 tenth; only the most bearish tenth made money short. Prior: low (about
15%) for the long side, moderate (about 30%) for the short side.

Mechanism (rule 10). 1. Counterparty: traders chasing or panic-selling a stock that is about to swing. 2. A fund
could do it but the names are small and jumpy. 3. Costs (~0.56% a trade here) eat most of the move; the test
decides.

## BOOM-ALL rules (fixed now)

- **Picks, uncapped:** every stock whose frozen BOOM1 score is at or above a line L, instead of the top 20. L is
  the BOOM1 score quantile in {top 1%, 2%, 3%} of each day's scored universe, chosen on 2019-2023 by the share of
  picks that move 8%+ with at least 10 picks a day on average. If fewer than 100 stocks score, no picks.
- **Side, by daily rank (no fixed cut):** among the day's picks, short the k with the lowest D6 score and go long
  the k with the highest, k in {3, 5}, chosen on 2019-2023 by mean net per side. Shorts need Alpaca shortable and
  easy to borrow today.
- **Exits and costs:** as BOOM-SHORT (entry at the first regular-session bar's open, exit at the +8% / -8%
  barrier touched first, else the close; NX3's cost model). Control: the same number of the day's other picks at
  random, same side.
- **Judged per side.** Longs and shorts are separate results.

## D7 arm: a direction model that reads the market (fixed now)

- Same picks, same target as D6 (which barrier, +8% or -8%, is touched first; neither = dropped from training).
- Inputs: D6's inputs plus market inputs known by 9:28 ET: SPY and QQQ pre-market move from the previous close,
  the pick's SIC-3 industry and its 10 most correlated stocks' pre-market moves (as ALIGN's related stocks),
  VIX-proxy (SPY 20-day realized vol), the previous day's SPY return, and the pick's own 5-day return.
- Model: XGBoost, same settings as D6, trained 2019-2022, its ranking cut chosen on 2023, then refitted on
  2019-2023 for the test. D7 replaces D6 in the BOOM-ALL rank rule for this arm only.

## Tests

The 2024-Sep 2025 years were already looked at in BOOM2's diagnosis, so for BOOM-ALL they are reported, not
deciding. D7 is a new model, so 2024-Sep 2025 is its first look.

- **BOOM-ALL (decides forward):** a $5,000 ledger shadow book (no orders), $500 a trade, max 10 a side a day.
  Passes per side at 100 closed trades: net > 0, NW t >= 2, beats the random control of the same side.
- **D7 (one look, 2024-01 to 2025-09):** passes if its rank rule's short side or long side has net > 0 after
  costs with NW t >= 2 on 100+ trades, and beats D6's rank rule on the same days. Pass: the D7 rank rule joins
  the BOOM-ALL book as a second ledger. Fail: written up.

BOOM-SHORT stays frozen and keeps running unchanged. Holdout from 2025-10-01 untouched for history.

## Amendment 1 (2026-12-04, before any BOOM-ALL or D7 number exists)

Source: Amit, 2026-12-04, asking why BOOM-SHORT barely trades and to build BOOM-ALL and D7 now ("do both BOOM and
add them to the dashboard"). Nothing below changes a rule above; it fixes details the registration left open.

- L: BOOM1's walk-forward is re-run as BOOM2's `boom2_picks` (same folds, seeds and training rows) and each day's top
  3% kept. The share of 8%+ movers per line uses BOOM1's daily label (`boom`). Lines averaging under 10 picks a day are
  not allowed; ties go to the smaller line.
- k: D6 scores come from BOOM2's walk-forward (trained on BOOM2's top-20 picks of earlier years, `side_d6`), so the
  first scored year is 2020 and k is chosen on 2020-2023. k is chosen for each side separately (k_short, k_long) by
  mean net per trade; ties go to the smaller k.
- Shorts: the k_short lowest D6 scores among the day's picks that are shortable and easy to borrow (a blocked name
  is skipped, the next lowest takes its place); longs: the k_long highest of the rest. The control for shorts is
  drawn from the borrowable other picks.
- The forward book runs inside BOOM-SHORT's morning job on the same scored universe, right after BOOM-SHORT's own
  decision is logged (BOOM-SHORT's decision is unchanged), with BOOM-SHORT's frozen BOOM1 and D6 models and its
  pre-market inputs (no pre-market bar = gap 0). It starts the first morning after L and k are written to
  `research/results/BOOMALL/BOOMALL_choice.json`. Ledger kinds `boomall_day`, `boomall_settle` (state-boomshort).
- D7 is built and run separately; nothing in its rules changes.

Code: `tracks/main/boomall_study.py` (nx3-study stages `boomall_picks`, `boomall_minutes`, `boomall`),
`tracks/main/boom_all.py`. Idea count unchanged.

## Amendment 2 (2026-12-04, D7 details, before any D7 number exists)

- Learner: the D7 rules above say "XGBoost, same settings as D6", but D6 is a CatBoost model (`boom2_study.side_d6`).
  D7 uses CatBoost with D6's exact settings, so the only difference from D6 is the new inputs.
- New inputs, all from raw 1-minute SIP bars 4:00-9:14 ET against the previous raw close: SPY's and QQQ's pre-market
  move, and the mean pre-market move of the pick's related stocks (ALIGN's `related()`: same SIC-3 plus the 10 most
  correlated over the 250 sessions before January 1 of the pick's year; SIC from EDGAR via DIR-PEER's cached map).
  SPY's 20-day volatility, SPY's previous-day return and the pick's own 5-day return are already D6 inputs
  (`spy_vol20`, `spy_r1`, `r5`), so they are not added twice.
- Training rows: BOOM2's top-20 picks (D6's rows) with the new inputs. Fit 2019-2022; k (3 or 5) per side chosen on
  2023 by mean net per trade of the rank rule on BOOM-ALL's picks at L; refit on 2019-2023; one look 2024-01 to
  2025-09 on BOOM-ALL's picks.
- "Beats D6's rank rule on the same days": D6 walk-forward scores (as BOOM-ALL's history) with BOOM-ALL's chosen k;
  the side's daily mean net under D7 minus under D6, paired by day, has a mean above 0.

Code: `tracks/main/boomd7_study.py` (nx3-study stages `boomd7_data`, `boomd7`), run after BOOM-ALL's stages.

## History results (2026-12-04, runs 47398000103, 47399142674, 47400951506, 47401367320, 47403175150)

BOOM-ALL choices (`research/results/BOOMALL/BOOMALL_choice.json`, 2019-2023): L = top 1% of the scored universe
(51% of picks moved 8%+, 22 picks a day; 2% gave 42%, 3% gave 37%); k_short = 3, k_long = 3.

| BOOM-ALL rank rule (D6) | Trades | Net per trade | Own t | vs random same side t |
|---|---|---|---|---|
| Shorts, k 3, 2020-2023 (choice) | 3,018 | +0.10% | 0.69 | 3.70 |
| Longs, k 3, 2020-2023 (choice) | 3,018 | -0.42% | -3.33 | 2.26 |
| Shorts, 2024-Sep 2025 (reported, not deciding) | 1,314 | +0.22% | 1.02 | 1.71 |
| Longs, 2024-Sep 2025 (reported, not deciding) | 1,314 | -0.75% | -3.72 | 0.44 |

BOOM-ALL is decided forward: the $5,000 book starts the next trading morning (2026-12-07), both sides as registered.
History expects the short side near break-even and the long side to lose.

BOOM-D7: FAILED (`research/results/BOOMD7/BOOMD7_result.json`). k 3 each side chosen on 2023. 2024-Sep 2025: shorts
+0.29% a trade, own t 1.38 (needs 2), vs random t 2.49, vs D6's rank rule +0.07%/day t 0.41; longs -0.70% a trade, t
-3.44. Caveat: the related-stocks input was present for only 30% of training picks (SPY and QQQ 100%), so that input
was weakly tested; reading the market's pre-market move added almost nothing over D6. Count unchanged (D7 = 178).
