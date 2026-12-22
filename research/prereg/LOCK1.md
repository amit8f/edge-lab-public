# LOCK1: scoring lock (research lab stage 4)

Registered 2026-12-17. Infrastructure, not an idea test: not counted (count stays 221, 236 with phase 1).
Asked by Amit on 2026-12-17 ("Scoring lock first"; his rule from the morning: evaluator protection before more
autonomous experiments).

## Why
An agent that runs and keeps its own experiments must not be able to change how they are scored, rewrite a result it
dislikes, or give itself more access.

## What is locked
`core/lock.py` lists it. Scoring and cost code (`core/stats.py`, `core/costs.py`, `config/risk.yaml`), the
append-only ledger (`core/ledger.py`), the AUTO loop scorers (`auto/harness*.py`, `auto/decide*.py`), the lab
(`lab/*.py`), the rules (`research/PROTOCOL.md`), and the lock itself (`core/lock.py`, `eval/LOCK.json`,
`.github/CODEOWNERS`, `.github/workflows/lock-check.yml`). Registered plans in `research/prereg/` may only be
appended to (amendments). Rows in `research/IDEAS.md` may be updated with results but never removed.

## How it works
1. `eval/LOCK.json` stores the SHA-256 of every locked file. Its hash is the scorer version.
2. Every AUTO loop trial row records `lock` (version) and `lock_ok` (locked files match). A result scored with
   `lock_ok` false, or under a version other than the one in force when its plan was registered, doesn't count.
3. `lock-check` runs on every PR from the base branch's copy of `core/lock.py` and never runs the PR's own code, so a
   PR can't weaken the check that judges it. It fails on any locked change unless the PR carries the
   `scoring-change` label.
4. Only Amit adds the `scoring-change` label. Claude never adds it, never merges, and never edits branch protection.
5. Study jobs commit results straight to `main`, so `main` can't require PRs. Instead `lock-check` also runs on
   every push to `main` (from the commit before the push) and opens a `lab-alert` issue when a locked file changed
   without a labelled, merged PR. Results scored after such a commit don't count until Amit reviews it.
6. The dashboard Report tab shows whether the lock is on and its version.

## Changing the lock
A deliberate change (new cost model, new gate) is a PR with the `scoring-change` label that also rewrites
`eval/LOCK.json` (`python -m core.lock --write`). Results before and after carry different versions and are never
pooled.

## Clarification 2026-12-22: the pre-merge check never ran

GitHub blocks `pull_request_target` in public repositories by default since 2026-12-02, so every pre-merge run since
LOCK1 failed at startup; only the check after a merge worked. The pre-merge check now uses `pull_request`. It still runs
the base branch's core/lock.py. What is lost: a PR that edits lock-check.yml also edits its own pre-merge check, so any
PR touching that file needs the owner to read its diff.
