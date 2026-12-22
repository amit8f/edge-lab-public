# edge-lab

An automated research system that looks for a tradable edge in US stocks, using free data and paper money.
It collects market data and news, trains models, trades them on paper every day, and records every result in
a way that can't be quietly changed afterwards.

**The honest result so far (December 2026):** nothing here is ready for real money. More than 200 ideas have been
registered and most of those tested have failed. Six news models did pass their registered live test of 100 paper
trades at the end of November. By December 22, three of the five that were also profitable had given nearly all of it
back. The working part is the machinery that tells a real edge from a lucky month.

Live results: [edge-lab-2ps.pages.dev](https://edge-lab-2ps.pages.dev)

## How it works

```mermaid
flowchart LR
  D["Free data<br/>prices, news, SEC filings, crypto"] --> R["Register the idea<br/>rules, test and pass mark"]
  R --> H["History test<br/>2019 to Sep 2025"]
  H -- fails --> X["Diagnosis and lesson"]
  X --> R
  H -- passes --> P["Paper book<br/>live, no real money"]
  P --> L["Append-only log<br/>hash-chained"]
  L --> V["Forward verdict<br/>against random picks, after costs"]
  L --> N["Nightly report<br/>what it missed and why"]
  N --> R
  L --> W["Public dashboard"]
```

1. **Write it down first.** Each idea gets a file with its rules, one main test and a pass mark before any
   result exists. The file's hash is timestamped outside this repo.
2. **Try to kill it on history.** Models train on older data and are tested on later data. A pass needs a
   t-statistic of 3 or more, after costs, against random stocks picked on the same day.
3. **Trade it on paper.** What survives runs live with fake money. Only this record can confirm an idea.
4. **Learn from the misses.** A nightly job lists every stock that moved 8% or more, whether the models saw
   it, and at which step it was lost.

## What the tests have shown

- **Which stocks will move is predictable; which way mostly isn't.** The BOOM1 model picks 20 stocks a night,
  and 55% of them moved 8% or more the next day in the history test, against 3% of all stocks. Direction
  models on the same stocks score 48-52%, a coin flip.
- **News helps, charts haven't.** The news models beat random picks in their history tests, and six passed
  their live test. Beating random isn't the same as making money, though: the first of them, NX3, passed while
  its own trades lost.
- **Costs decide.** Many ideas beat random picks and still lose after spreads and fees.
- **Automated tuning overfits.** AI agents spent about 200 trials improving each of three models. All three
  then did worse than the originals on a year they hadn't seen.

More in [research/LESSONS.md](research/LESSONS.md) and [research/DIAGNOSES.md](research/DIAGNOSES.md).

## How cheating is prevented

| Risk | Guard |
|---|---|
| Changing the rules after seeing results | Plans are registered first, then only amended with a date |
| Trying many ideas and showing the lucky one | Every idea is counted in [IDEAS.md](research/IDEAS.md), failures included |
| Using information from the future | Point-in-time data, filing dates, delisted stocks kept, a locked holdout |
| Editing the trading record | Logs are append-only and hash-chained ([core/ledger.py](core/ledger.py)) |
| Loosening the scoring | Scoring code is locked; a change needs the owner's label ([core/lock.py](core/lock.py)) |

The full rules are in [research/PROTOCOL.md](research/PROTOCOL.md).

## Built with

Python, XGBoost, LightGBM, CatBoost and scikit-learn. FinBERT and other language models read the news. About 80
GitHub Actions workflows run the studies and the live jobs, Alpaca supplies prices, news and paper accounts, SEC EDGAR
the filings, and Cloudflare Pages the dashboard.

| Path | What |
|---|---|
| `core/` | Data access, statistics, costs, the log and the scoring lock |
| `tracks/` | The strategies: main ($5+ stocks), penny ($1-5), news, crypto, day bot |
| `adaptive/` | Paper books that adjust themselves inside fixed limits |
| `auto/` | Loops where an AI proposes a model change and fixed code scores it |
| `lab/` | The nightly report on missed moves and losses |
| `dashboard/` | The public dashboard |
| `research/` | Rules, registered plans, results, lessons |

## Running the tests

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
```

They use synthetic data and need no keys. The live jobs read their keys from GitHub Actions secrets, and each
keeps its records on its own `state` branch.

This is phase 2. Phase 1 tested 15 ideas; one part of it is public:
[market-news-signal-proj](https://github.com/amit8f/market-news-signal-proj). What it taught is in
[docs/RETHINK.md](docs/RETHINK.md).

Not investment advice.
