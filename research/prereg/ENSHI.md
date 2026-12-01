# ENS-HI: NX3-HI's high bar on the NXM ensemble (news track)

Registered 2026-12-01, before any ENS-HI number is computed. Source: monthly review 2026-12-01
(`research/notes/MONTHLY_2026-12-01.md`); Amit chose "All three" on the review card the same day.
The idea comes from the forward books: NX3-HI (one model, high bar) and NXM-ENS (five models averaged, normal
bar) are the two best forward books after November. It is post-hoc to those forward results, so this history
can only reject (PROTOCOL rule 4); a forward book decides (rule 23). One idea. Phase-2 count 208 -> 209 (phase 1 +
phase 2 = 224). NX3, NX3-HI and NXM are unchanged.

## Question

If NXM's ensemble (`ENS` in `NXM.md`: the mean of the five models' effects, each divided by its own fire cut)
fills its 3 long and 3 short slots only with events whose ensemble confidence is at least 1.5 (NX3-HI's bar),
does the picked book beat the same-day random control after costs, and does it make money on its own?

## Rules

Everything is NXM's ENS arm (events, inputs, walk-forward refits each test year 2019 to 2025-09 with the same
seeds, firing rule, entry minute and price, next-close exit, costs, 3+3 slots in time order, control as in NX3),
except: a fired event takes a slot only if its ensemble confidence c = |mean of e_i / cut_i| >= 1.5. Shorts ignore
borrow in history, as NX3's do. Holdout from 2025-10-01 untouched.

## Primary test (history)

Daily ENS-HI pick book minus control, pooled over test days: mean > 0 and Newey-West (5 lags) t >= 1.5 (the
near-miss bar), AND the picks' own mean net per trade > 0 (rule 25).

## Reported, no rule

- ENS-HI minus NX3-HI on days both have picks (paired daily difference, NW t), and the share of picks they share.
- Picks per day, days with no pick, per year; longs and shorts separately.
- In-sample score beside test score (rule 21).

## If it passes

A $5,000 ledger book beside NX3-HI in NX3's live job (no orders), $500 a trade, same-day random control.
Forward rule: at 100 closed trades, book minus control NW t (5 lags) >= 2 and own net per trade > 0.

## Prediction (written first)

The ensemble's average confidence is more compressed than one model's, so c >= 1.5 will keep fewer events than
NX3-HI. Probability the primary test passes: about 0.45; probability it beats NX3-HI with paired t >= 2: about 0.1.

## Clarification 2026-12-01 (before any ENS-HI number exists)

- The bar is NX3-HI's, read the same way: confidence c = |ENS effect| / ENS fire cut >= 1.5, where the ENS effect is
  the mean of the five members' e_i / cut_i and the ENS fire cut is NXM's (the training years' 90th percentile of
  |ENS effect|). This is the "1.5x the yearly fire cut" of the review; the formula under Rules left out the ENS cut.
- The test-year effects come from NXM-VOTE's stored walk-forward (`cache/nxvote`, the same `nxm_study.fit_arms`
  ensemble, refitted each test year; recomputed the same way if the cache is gone). NX3-HI on the same events is
  XGBoost's e / cut >= 1.5 from the same file.
- Rule 21: the in-sample score isn't recomputed (the stored file has test years only); NXM's ENS in-sample vs
  out-of-sample check is in `results/NXM/NXM_walkforward.json`. Reported as such.

## Result 2026-12-01 (logged after the run)

History passed (run 46726011135, `research/results/ENSHI/ENSHI_result.json`): pick minus control +0.99%/day, NW t
5.06 over 1,527 days; own net +0.19% per trade over 5,259 trades. Own net was below 0 in 2019, 2022 and 2024. Per the
plan, the forward $5,000 ledger book starts 2026-12-02 (`tracks/news/enshi_live.py`, kinds enshi_day / enshi_settle
in NX3's live job), judged at 100 closed trades. Count unchanged (209 / 224).
