# SLOWNEWS1: rank stocks once a month on six months of their headlines

Registered 2026-12-24, before any SLOWNEWS1 number is computed. Source: the 2026-12-24 research review of what large funds
do that this project doesn't, told to Amit that day as the next history test (his rule of 2026-12-17 allows history tests
without asking). One idea. Phase-2 count 228 -> 229 (phase 1 + phase 2 = 244).

## Question

Do the 50 stocks whose last six months of headlines a simple text model likes most beat the average stock over the next
month, after costs?

## Mechanism (rule 10)

1. Other side: investors who react to a headline's first impression and leave the rest for later. Didisheim, Kelly,
   Pourmohammadi and Tian (working paper, May 2026; 6.7 million Reuters articles, 1996-2022) find that news keeps predicting
   returns for months, and that averaging about six months of it works best after costs.
2. Why it stays: weak reason. A large fund can trade this too, so nothing protects it except slow decay. What a small
   account gains is cost: one trade a month instead of one a day.
3. Published, so expect well under the paper's gross Sharpe of 3.1 (1.4 in large stocks), which used 26 years, both sides and
   a language model.

**What was seen first.** NX3 and its relatives (next-day exits), NXE-H20 (20-day hold, not clearly better), M6 (analyst
headlines over 90 days, failed closest at 6 months), M10. Same headlines and years, used many times, so this history can only
reject (rule 4).

## Data

- Universe and prices: M3's (`research/prereg/M3.md`), common stocks at $5+, delisted kept, on each month's last trading day
  t. M3's panel needs a year of prices, so its first month-end is 2017-01. Entry at the next open, exit at the close of the
  next month's last trading day. Nothing after 2025-09-30.
- Headlines: the stored Benzinga months 2017-01 to 2025-08, articles that name exactly one stock. The same headline for
  the same stock within 3 days counts once. An article belongs to the first month-end t on or after its New York date.
- A stock that changed its ticker loses the headlines under the old one. Not fixed, only noted.

## Model

- One document per stock and month: its headlines joined, lower case, every number written as one symbol, words and
  two-word phrases. A term is used only if at least 100 different stocks had it in the training months, which keeps company
  names out. Weight: log(1 + count) x inverse document frequency, each document scaled to length 1.
- Ridge regression on the stock's percentile rank of next-month return within the month, minus 0.5. Training: every earlier
  signal month from 2017-01 whose return was known before the test year began. Refit once a year, first for 2018.
- Penalty from {1, 10, 100, 1,000}: the best mean monthly rank correlation on the last quarter of the training months,
  fitted on the ones before.
- **Score at t** = the mean of the document predictions over the last six month-ends, each made by the model in force that
  year, 0 for a month without headlines. A stock needs one document in the six.

## Primary test

Signal months 2019-01 to 2025-08 (80). Each month: mean return of the 50 highest scores, minus the mean of the whole
universe, minus 0.41% (V4's measured spread) x the share of names replaced. Passes only if all hold:
1. mean > 0, Newey-West t (3 lags) >= 3, block-bootstrap 95% interval above 0 (6-month blocks);
2. alpha on the Fama-French five factors plus momentum > 0, t >= 2 (rule 11);
3. M3's replication of the published momentum and market series passes (rule 14);
4. rule 21: AUC for "beats the month's median stock" on training documents is within 0.10 of the one on test documents.

## Control

50 stocks drawn at random each month from those with a score (numpy default_rng(20261224 + date ordinal)), same costs.

## Reported, no rule

- The simple rival: the same ranking by Loughran-McDonald positive minus negative words over six months, and the difference.
- The 50 picks' own return after costs, and minus SPY; IBKR's minimum commission at $5,000 (top 20, $250 each: +0.28% per
  replaced name).
- One month of headlines instead of six; three-month hold; top 20; the largest 500 stocks only; top minus bottom tenth; per
  year; turnover; deflated Sharpe with 244 trials; the 15 words with the highest and lowest weights in the last model.

## After

A pass is proposed to Amit as a monthly paper book tested forward. A failure gets a diagnosis and closes monthly
headline ranking with word counts. A better language model would be a new idea and can't be tested on years it was trained on.

## Prediction (written first)

Rank correlation about 0.01, top 50 about +0.1% a month before costs, t under 1.5. Half the size of the paper's large-stock
result would give t of about 2, still short of 3. P(pass) about 0.05.

## Bug fix (2026-12-24, before any return of the picks was seen)

The first run (51512031464) fitted the models and printed their AUC and rank correlations, then stopped: M3's panel already
has a column called "score". That column is now left out. Rules, model and penalties are unchanged. The penalty chosen was
the largest on the grid (1,000) in the years printed; the grid stays as registered.

## Result (2026-12-24, run 51516322617): FAILED

80 months, about 1,700 stocks a month, 1.34 million headlines in 366,000 stock-months. M3's replication passed.

| Per month | Mean | NW t |
|---|---|---|
| Top 50 minus the universe, before costs | +0.04% | 0.17 |
| **Top 50 minus the universe, after costs (the test)** | **-0.11%** | **-0.43** |
| Top 50 minus SPY, after costs | -0.45% | -1.84 |
| Simple rival: positive minus negative words, after costs | -0.06% | -0.20 |
| Top 50 minus 50 random stocks with news | +0.34% | 1.02 |
| Top tenth of scores minus the bottom tenth, no costs | +0.04% | 0.08 |

1. Mean above 0 with t >= 3: failed. The 95% interval is -0.55% to +0.39%.
2. Factor alpha -0.29% a month, t -1.58. Failed.
3. Replication passed. 4. Training AUC was 0.04 above the test AUC (0.10 allowed). Passed.

The random control replaces nearly every name each month, so it pays far more in costs than the picks (36% replaced); its
line says little. The picks' own return was +0.81% a month after costs, below SPY's.

Reported: one month of headlines -0.22% (t -0.92); three-month hold +0.26% (t 0.43); top 20 with IBKR's minimum -0.28%
(t -0.76); largest 500 stocks -0.25% (t -1.63). Best year 2021 (+0.45% a month), worst 2022 (-0.50%). Deflated Sharpe
0.0005. The model's top words are analyst and guidance terms ("raises price", "goldman", "fy"), its bottom ones mostly
biotech ("therapeutics", "hc wainwright", "study").
