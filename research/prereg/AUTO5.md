# AUTO5-AUTO7: second round of self-improving loops, with a strict keep rule and a control loop (idea 218 / 233 with phase 1)

Registered 2026-12-16, before any AUTO5-7 trial runs. Source: Amit, 2026-12-16 (research swarm, decision card "That +
3 ideas": "loop keep-rule and crash repair"). One idea; its four loops are not separate ideas. Every trial is logged.

**Why a second round.** AUTO2-4 reach their 200-trial cap within days. Their keep rule (+0.05 Sharpe over the best so
far) is small against the noise of a three-year Sharpe (about 0.6), so most kept steps may be luck; their best kept
recipes mostly trade less. 2026 studies of LLM strategy search found most gains vanish out of sample (Gencay arXiv
2608.27734, 2611.14539; "Hard to Fool" 2611.06607; REUSE 2609.33180); notes in
`/mnt/project-files/research-scan/swarm-2026-12-16/loops.md`. AUTO2-4 continue to their own checks unchanged.

**Loops** (each on its own branch, workflow `auto-models2.yml`, up to 15 trials a night, 200 trials each):

| Loop | Starts from |
|---|---|
| auto5 | NX3-HI (`auto/loops/auto2/start.py`, the frozen original) |
| auto6 | NXM Ensemble (`auto/loops/auto3/start.py`) |
| auto7 | NXM LightGBM (`auto/loops/auto4/start.py`) |
| auto5c | Control: the LightGBM start, same agent and rules, on events whose outcome columns (ret, mret, spy_ret, net long and short) are shuffled among events of the same day and kind (seed 20261216). Inputs are untouched, so anything it "finds" is search luck. |

**Harness (`auto/harness3.py`, frozen).** harness2's events, 3+3 book, costs, sandbox, safety and look-ahead checks,
and walk-forward over 2020, 2021, 2022. Each trial also reports its daily net series, per-year results and its daily
mean at twice the costs.

**Keep rule (`auto/decide3.py`, frozen).** Trial 0 (the start) is the baseline. A later proposal is kept only if all
hold: (1) at least 300 trades over 2020-2022; (2) daily net mean > 0 in each of 2020, 2021, 2022; (3) daily net mean
> 0 at twice the costs; (4) paired with the current kept version day by day, mean gain > 0 with Newey-West t (5 lags)
>= 1.5. The agent (`auto/program3.md`) sees only "kept" or which gate failed, never a Sharpe. Each trial's daily
returns go to `daily.jsonl`. Proposer: Gemini first, then Groq; smoke test and up to 2 repairs as in AUTO2's
2026-12-16 clarification.

**Checks (each once per loop, after 200 trials or 30 nights).**
1. 2023 (one look): the best kept recipe vs its start on 2023, paired daily gain mean > 0 with NW t >= 1.5, AND the
   loop's best kept tuning Sharpe is above the control auto5c's best kept tuning Sharpe. 2023 will by then have been
   looked at once by AUTO2-4's own checks (other recipes); that reuse is stated here.
2. Forward: a loop passing 1 gets a log-only forward copy beside its original on the dashboard, replacing nothing
   until it beats the frozen original forward over 4 weeks and 30 closed trades (Plan v3); real money still needs
   PROTOCOL.md's 100 trades and Amit's signature. 2024-Sep 2025 is not used: AUTO2-4 use it, and a second look
   would not be clean.

**Prediction (written first).** The gates throw away most proposals; fewer than 10 kept steps per loop. The control
keeps a few steps too (luck passes t >= 1.5 about 7% of the time). P(a loop passes check 1) about 0.15 each.

**Dashboard.** AUTO5, AUTO6, AUTO7 and AUTO5C rows in the loops panel (tries, kept, last verdicts), same as AUTO2-4.
