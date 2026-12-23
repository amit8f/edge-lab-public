# COST-HI: NX3-HI takes a slot only when the expected move is at least 3 times the real cost

Registered 2026-12-22, before any COST-HI number is computed. Source: the 2026-12-22 research review ("expected move
at least 3x measured cost"), told to Amit that day as the next history test; Amit's rule of 2026-12-17 allows history
tests without asking. One idea. Phase-2 count 226 -> 227 (phase 1 + phase 2 = 242).

## Mechanism (rule 10)

1. Other side: market makers, who quote wide right after news on small stocks. Nobody is out-traded here; the gain is
   not paying them when the forecast is too small to cover it.
2. Why it stays: a $5,000 account can walk away from any trade. A large fund needs the volume.
3. Published: cost-aware selection (Garleanu & Pedersen 2013; Frazzini, Israel & Moskowitz 2018; Novy-Marx & Velikov
   2016's buy/hold rules). It is standard practice, so the edge itself is still NX3's.

**What was seen first.** COST1 (2026-11-24): on uncapped NX3-ALL-HI, skipping entries with a half-spread above 0.5%
gained +0.35% a day in 2024-2025. That ignores how large each forecast is, and it was never tested in the 3+3 slots
that NX3-HI really trades. NX3-HI's forward log (149 trades, last 45 losing) was also seen. All these years have been
used many times, so this history can only reject (rules 4 and 23).

## Rules

Candidates, models, seeds, entries, exits and $500 trades are NX3-HI's (`NX3HI.md`): fired events with confidence of
at least 1.5, walk-forward test years 2019 to 2025-09, the first 3 long and first 3 short each day in time order.

- Expected move = |e| x vol20 x sqrt(1.5): the model's forecast turned back into a return, the reverse of its label.
- Cost known at entry = 2 x the quoted half-spread at the entry minute (COST1's measurement; the exit is assumed as wide
  as the entry) + commission, fees and borrow (`adaptive/costs.py`).
- A candidate takes a slot only if expected move >= 3 x that cost. A skipped candidate doesn't use the slot, so the
  next one in time order can. No valid entry quote: skip too, because live we wouldn't know the cost.
- 3 is fixed in advance and is not tuned.

P&L uses measured half-spreads at entry and exit (flat cost where the exit quote is missing). A day is the sum of its
trades' nets x $500 / $5,000; a day with candidates but no trade counts as 0.

## Primary test

Over all days with at least one candidate, 2019-01 to 2025-09. Passes only if all hold:
1. COST-HI minus NX3-HI, per day, both with measured costs: mean > 0, NW (5 lags) t >= 3.
2. COST-HI's own net per trade > 0, and its month-bootstrap 95% interval for the daily mean is above 0.
3. COST-HI minus a random control: the same number of trades per side drawn at random from the day's candidates that
   have an entry quote (mean of 200 draws, seed 20261222): mean > 0, NW t >= 2.
4. Alpha of its monthly return on the Fama-French five factors plus momentum > 0, t >= 2 (rule 11).

## Reported, no rule

- The simple rival: COST1's rule (skip half-spread above 0.5%) in the same 3+3 slots, and COST-HI minus it. If COST-HI
  passes but doesn't beat it (t < 2), the simpler rule is the one to propose.
- Trades, share of candidates skipped, per side, per year, 2019-2023 against 2024-2025, median cost and expected move
  of kept and skipped trades, realised net of the skipped ones, deflated Sharpe with 242 trials.
- Is the forecast's size worth anything? Mean gross return by fifth of expected move.
- k = 2 and k = 5, exploratory.

## After

A pass is proposed to Amit as a log-only copy beside NX3-HI, tested on forward data only. NX3-HI and MERGE1 don't
change. A failure gets a diagnosis.

## Prediction (written first)

Measured costs make plain NX3-HI lose in history. The filter removes about half the trades and improves the daily result
clearly (test 1 likely passes), but the kept trades' own net is close to zero, so the bootstrap or alpha test fails.
P(pass) about 0.2.

## Result (2026-12-23, run 51196864970): FAILED

1,513 days with a candidate, 11,382 candidates, entry quote found for 95%. Both books pay measured spreads.

| Book | Trades | Net a trade | Daily mean | NW t |
|---|---|---|---|---|
| NX3-HI as it is | 5,356 | -0.20% | -0.070% | -1.34 |
| COST-HI (move >= 3 x cost) | 1,761 | +0.10% | +0.012% | 0.30 |
| Simple rival (half-spread <= 0.5%) | 4,113 | +0.19% | +0.051% | 1.13 |

1. COST-HI minus NX3-HI: +0.081% a day, t 2.12 (3 needed). Failed.
2. Own net +0.10% a trade, but the daily mean's 95% interval is -0.051% to +0.074%. Failed.
3. Minus random same-day candidates: +0.048% a day, t 2.01 (2 needed). Passed, just.
4. Factor alpha +0.03% a month, t 0.04 (2 needed). Failed.

Reported: 82% of candidates skipped; COST-HI minus the simple rival -0.039% a day (t -1.23); 2019-2023 -0.21% a trade,
2024-2025 +1.20%; longs -0.06%, shorts +0.26%; deflated Sharpe 0.005. Exploratory: k = 2 +0.39% a trade (own t 1.41),
k = 5 -0.36%.

**Limits.** The NX3 data was rebuilt on 2026-12-22 after GitHub deleted it. The rebuild gives 11,382 candidates where
COST1 had 12,673 in November (1,513 pick days against 1,533). The cause was not pinned down; models refitted on slightly
different events shift the firing cut. Both arms use the same rebuilt data, so the comparison is fair, but the figures
are not exactly comparable with November's.

The prediction (fails on the bootstrap or alpha test) was right, except that test 1 also failed.
