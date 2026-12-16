# LLMQ1: a small LLM answers fixed questions about each news event; a ridge model trades on the answers (idea 219 / 234 with phase 1)

Registered 2026-12-16, before any answer or result exists. Source: Amit, 2026-12-16 (research swarm, decision card
"That + 3 ideas"). Based on Chen, Kelly and Xiu, "Expected Returns and Large Language Models" (arXiv 2612.17923,
Dec 2026): Llama 3.1 8B answers fixed questions about anonymised articles, ridge regression on the answers predicts
the next open-to-open return; after the model's Dec 2023 training cutoff the long-short Sharpe is 3.73 before costs,
best 1.66 after.

**Question.** Do a small LLM's answers to fixed questions about NX3's pre-open headlines predict the next-close
return well enough to trade a 3+3 book after costs, on dates after the LLM's training cutoff?

**LLM.** Llama 3.1 8B Instruct (Meta, training cutoff December 2023), one fixed quantised build (GGUF Q4_K_M, the
file's hash logged), run locally on GitHub Actions CPUs, temperature 0. Free and frozen, so history after its cutoff
is a fair test (CLAUDE.md: LLM outputs are validated only after the model's cutoff). Each event's first headline,
with the ticker and company name replaced by "the company", gets the 20 questions below in one prompt; each answer is
P(yes) from the yes/no token probabilities. Only the answers (numbers) are stored; no headline text is committed.

**The 20 questions (fixed now).** Does the news: (1) report earnings or revenue above expectations; (2) below
expectations; (3) raise guidance; (4) lower or withdraw guidance; (5) announce a share offering, placement or other
dilution; (6) announce a buyback or dividend increase; (7) say the company will be acquired; (8) say the company is
acquiring another; (9) report a regulatory approval (FDA or other); (10) report a regulatory rejection, warning or
delay; (11) report positive trial or study results; (12) report negative trial or study results; (13) announce a new
contract, order or partnership; (14) report a lawsuit, investigation or fine against the company; (15) report an
analyst upgrade or target raise; (16) an analyst downgrade or target cut; (17) report a management departure;
(18) seem likely to raise the company's revenue materially; (19) seem surprising rather than expected; (20) seem
clearly good for the stock price.

**Data.** NX3's real pre-open events (same event table as NX3 and AUTO2), 2022-01-01 to 2025-09-30 (exit on or
before 2025-09-30; the holdout from 2025-10-01 stays untouched). Fit years 2022-2023 (before the cutoff: any
memorisation there only affects the fitted weights), test 2024-01 to 2025-09 (after the cutoff).

**Model and book.** Ridge regression (alpha 10, answers standardised on the fit years) of NX3's label (the event's
return to the next close minus SPY's) on the 20 answers; refit once, on 2022-2023, never on test data. Trades: each
test day, the 3 events with the highest prediction above +0.5% and the 3 lowest below -0.5% (shorts easy to borrow),
by time as NX3's 3+3 cap does, entry at NX3's entry, exit next close, NX3's costs with borrow. $500 a trade.

**Primary test (one look).** On 2024-01 to 2025-09: daily net P&L mean > 0 with Newey-West t (5 lags) >= 2, AND minus
a same-day random control (3+3 random events from the same day's pool, 200 draws averaged) mean > 0 with NW t >= 2.
Exploratory: added to NX3's inputs; answers' correlation with NX3's FinBERT inputs; longs and shorts apart; the
Gemini Decisions API (unknown cutoff) only on forward data.

**Pass / near miss.** A pass or a near miss (both t >= 1.5) gets a forward ledger book LLMQ1 on the dashboard, with
answers made live by the same model each morning. Verdict at 100 trades.

**Prediction (written first).** Headlines carry less than full articles and our book is not small-cap heavy as theirs
is, so the gain is smaller; P(pass) about 0.2. Cost: about 30,000 events times ~10 seconds on CPU, spread over
parallel Actions jobs.

**Clarification 2026-12-16 (written before any answer exists).** Details the registration left open, fixed here.
(1) Pre-open events are NX3's real events with decision time at or before the open (`mins_open <= 0`); the first
headline is the earliest headline NX3 counts for the event (its 3-day repeat rule applied) after the previous close.
Ticker and company name become "the company". (2) The prompt is Llama 3.1's chat format: a fixed system line, then
one user turn with the headline and all 20 questions, then "Answer question i with Yes or No." and the assistant
header; the answer to question i is P(yes) = the softmax of the "Yes" and "No" next-token scores. The headline and
questions part is computed once per event and reused for the 20 endings. Build: llama-cpp-python 0.3.16 (CPU), file
`Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` from bartowski's Hugging Face repo; its SHA-256 is stored with every answer
and the test refuses mixed files. (3) All pre-open events share one decision time, so the book's 3 longs and 3 shorts
are the highest and lowest predictions past the +-0.5% line (ties by symbol). "Easy to borrow" uses the stand-in
SHORT-FIX used, since the history has no borrow data: 20-day dollar volume >= $20M and price >= $5. (4) Daily net P&L
is the sum of that day's trade returns after costs (equal $500 trades), 0 on a test day with no trade; the control
draws as many longs (from the day's events) and shorts (from its liquid events) as the book took, 200 draws averaged.
(5) The exploratory "added to NX3's inputs" run is left for a later registration if the primary passes. Code:
`tracks/news/llmq1_study.py`, workflow `llmq1` (items, answer in 12 resumable shards, test).

**Note 2026-12-16 (before any answer is used).** The items stage found 163,470 pre-open events with a headline
(2022: 40,809; 2023: 42,907; 2024: 43,919; 2025 to Sep: 35,835), not the ~30,000 the registration guessed. A 5-item
smoke run measured roughly 15 seconds per event per machine, so all of them take about 680 machine-hours. Nothing in
the design changes; the answering runs at weekends (12 machines, a self-restarting chain) so it doesn't hold up the
live trading jobs, and the test waits until every event is answered.
