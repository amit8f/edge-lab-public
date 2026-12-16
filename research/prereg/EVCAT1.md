# EVCAT1: each news type's recent average return as an NX3 input (idea 220 / 235 with phase 1)

Registered 2026-12-16, before any result exists. Source: Amit, 2026-12-16 (research swarm, decision card "That + 3
ideas"). Based on He, "The Information Content of News Embeddings" (arXiv 2611.33458, Nov 2026): simple event
categories explain 65-80% of what text embeddings predict, and after costs the category signal keeps a Sharpe of 2.50
against 0.79-1.24 for embeddings.

**Question.** Does adding "how stocks did after this kind of news recently" to NX3's inputs improve NX3's 3+3 book?

**New inputs (point in time).** NX3's headline types are its 12 flags (`nx1_study.FLAGS`: earnings, guidance,
analyst_up, analyst_down, offering, merger, ...). For an event on day d, for each flag it has: the mean of NX3's label
(return to the next close minus SPY's) over real events with that flag in the previous 250 trading days whose exit is
before d. `cat_ret` = the mean of those over the event's flags (events with no flag use all real events); `cat_n` =
the number of past events behind it. Nothing else changes: same XGBoost settings, same placebo baseline, same 1.0
firing line rule, same 3+3 book, costs and entry.

**Design.** NX3's walk-forward (train on events whose exit is 14+ days before Jan 1 of the test year, test that year)
for 2019 to Sep 2025, once with NX3's 37 inputs and once with 39. No parameter is tuned: the 250-day window and the
no-flag rule are fixed here.

**Primary test (one look).** Daily net P&L of NX3+EVCAT minus NX3, same days, 2019-01 to 2025-09: mean > 0 with
Newey-West t (5 lags) >= 2, and NX3+EVCAT's own net mean > 0. Exploratory: NX3-HI's bar; per year; the trades that
change.

**Pass / near miss.** Pass, or near miss (t >= 1.5), gets a forward shadow book NX3-EVCAT beside NX3 on the
dashboard (log only), verdict at 4 weeks and 30 trades vs NX3 (Plan v3).

**Prediction (written first).** XGBoost already sees the flags, so most of this is there; the new part is how a type's
reaction drifts over time. P(pass) about 0.2.
