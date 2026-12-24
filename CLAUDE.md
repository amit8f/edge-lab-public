# edge-lab

A pre-registered search for a tradable edge in US stocks (and some crypto) on free data, run as paper
trading by scheduled GitHub Actions jobs. The owner is Amit. Phase 1 (`breakout-scanner`,
`market-news-signal-proj`) and the private `edge-lab` repo are history: read them, don't change them.

## Where things are

| Need | Read |
|---|---|
| The rules of the research, 25 of them | `research/PROTOCOL.md` |
| Every idea and its outcome, with the running count | `research/IDEAS.md` |
| One idea's frozen plan and its amendments | `research/prereg/<ID>.md` |
| Why ideas failed, and what that taught | `research/DIAGNOSES.md`, `research/LESSONS.md` |
| The current plan (v2 is superseded) | `docs/PLAN_V3.md`, `docs/PLAN_V3_DECISIONS.md` |
| What a job does and when | the first lines of `.github/workflows/<job>.yml` |

Code: `core/` (data, stats, costs, ledger, lock), `tracks/` (main, penny, news, crypto, day1), `adaptive/`
(self-adjusting books and scouts), `auto/` (AI model-search loops), `lab/` (nightly misses and loss report),
`paper/`, `dashboard/`, `eval/LOCK.json`.

Live results aren't on `main`. Each job keeps its own orphan branch, `state` or `state-<job>`, restored and
saved by `deploy/state.sh`. The dashboard (https://edge-lab-2ps.pages.dev) reads the summary that
`dashboard/build.py` writes to `state-dash`. Quote current results from there, not from a document.

## What needs Amit

Go ahead without asking on: reading anything, bug fixes, tests, dashboard work, and history tests of a new
idea (propose, register, run, report), as long as every attempt is logged and the holdout stays untouched.
Carry the work through to an open PR with the result in it.

These wait for his yes, because they change what the forward record means or can't be undone:

- starting a paper book, or changing a live strategy, threshold, size or the six-slot cap
- a new data provider or account, anything paid, anything with real money
- until 2027-03-24, any new model, exit or filter built on the 2015-2025 headlines (he paused them on 2026-12-24;
  `docs/PLAN_V3_DECISIONS.md`, last entry)
- merging a PR (he merges) and the `scoring-change` label (only he adds it)

If he asks for something that breaks a rule here, name the rule and what it protects, then let him decide.

## Rules that protect the results

- **Paper only.** No live-money order until Amit writes otherwise in `research/PROTOCOL.md`.
- **Register first.** The plan goes in `research/prereg/<ID>.md` and a row in `research/IDEAS.md` before any
  result exists; a rule chosen after seeing results proves nothing. After that, plans only get dated
  amendments. Negative results stay, and each result is reported with the running idea count.
- **Holdout.** Label dates from 2025-10-01 on are off limits to historical screens. Forward paper data is
  the confirming test.
- **Fair comparison.** Every idea has a same-day random control and pays the costs in `config/risk.yaml`.
  Report the book's own mean after costs next to its edge over the control: a book can beat random and
  still lose money (rule 25).
- **Failures get a diagnosis** in `research/DIAGNOSES.md` in the same PR (rule 24). A fix picked from
  results is a new counted idea, tested on data its parent never saw (rule 23).
- **Tracks stay separate.** They share data and the ledger, never models, thresholds or fitted parameters,
  unless a registration says so.
- **Logs are append-only.** Forward logs are hash-chained (`core/ledger.py`). Don't edit or delete one, even
  to fix it: log a correction.
- **Scoring is locked.** `core/lock.py` lists the locked files (stats, costs, ledger, risk.yaml, the AUTO
  scorers, `lab/`, PROTOCOL.md). To change one, run `python -m core.lock --write` in the same PR and tell
  Amit that the check stays red until he adds the label.
- **LLM prompts and `auto/program*.md` are part of registered experiments.** They run on Gemini, Groq and
  Llama. Don't tidy them.

## Data traps

- Alpaca bars: pass `feed=sip` and `adjustment` every time: `all` for labels and returns, `raw` for
  point-in-time price, dollar volume, market cap and paper fills. End requests at now minus 16 minutes,
  the free plan's limit.
- Keep delisted stocks, drop zero-volume bars, and end a series at a gap of more than 15 calendar days (the
  ticker may have been reused).
- Use only what was public at decision time. SEC facts count from their filing date. Nightly jobs run after
  10pm ET because Forms 3/4/5 accepted until then carry that day's date.
- An LLM's output is a valid feature only for dates after that model's training cutoff.
- Load history in batches of about 500 symbols, written atomically; all of it won't fit in memory.

## This repo is public

No raw Benzinga headlines, secrets, or personal details in commits, logs, PRs or the dashboard. Secrets come
from GitHub Actions secrets or `.env`; Amit types them in himself, so never ask him to paste one.

## Working here

- Branch from `origin/main` as `claude/<topic>-<timestamp>` and open a PR. Study jobs commit results to
  `main`, so fetch first. Never push to `main` by hand or force-push.
- Make the smallest change that fully does the job. List other problems you notice; don't fix them in the
  same PR.
- A new idea, book or test appears on the dashboard in the same PR.
- Tests use synthetic data and no network. Nothing runs them on GitHub, so they have to pass here before a
  push. Use Python 3.12 with `requirements.txt`: newer library versions fail in five test files that have
  nothing wrong with them. Run the files for what you changed while working, then the whole suite once
  before pushing. It takes about ten minutes, so run it in parallel and in the background:
  `ls tests/test_*.py | OMP_NUM_THREADS=1 xargs -n 1 -P 4 python -m pytest -q`. Then
  `git checkout -- catboost_info`, which the tests dirty. A change to documents alone needs only
  `tests/test_lock1.py`.
- GitHub starts scheduled jobs late or skips them. Check that a run happened before reading its result, and
  dispatch it by hand if it didn't. A new workflow can only be dispatched once it's on `main`.
- For a study use the `preregistered-study` and `equity-data-qa` skills.

## Reporting to Amit

Lead with the answer and what he has to do, in plain words: explain a statistic or a piece of jargon the
first time, and give GitHub steps click by click with full links. Say everything you changed, and whatever
failed, was assumed or wasn't checked. State as fact only what a file, log or test showed.
