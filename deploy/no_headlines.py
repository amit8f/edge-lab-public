"""Stops a commit that would publish headline text (CLAUDE.md: no raw Benzinga headlines in this public repo).

  python3 deploy/no_headlines.py            the files staged for commit (jobs run it after `git add`)
  python3 deploy/no_headlines.py FILE...    these files

It looks for a `headline` or `title` field holding text in .json, .jsonl and .csv files. Standard library only.
"""
import csv
import json
import subprocess
import sys

FIELDS = {"headline", "title"}


def in_json(o):
    if isinstance(o, dict):
        return any((k.lower() in FIELDS and isinstance(v, str) and v.strip()) or in_json(v) for k, v in o.items())
    return isinstance(o, list) and any(in_json(x) for x in o)


def has_headlines(path):
    if path.endswith(".csv"):
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            return any((c or "").strip().lower() in FIELDS for c in next(csv.reader(f), []))
    if not path.endswith((".json", ".jsonl")):
        return False
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    try:
        return in_json([json.loads(x) for x in text.splitlines() if x.strip()] if path.endswith(".jsonl") else json.loads(text))
    except ValueError:
        return any(f'"{k}"' in text.lower() for k in FIELDS)


def main(files):
    if not files:
        files = subprocess.check_output(["git", "diff", "--cached", "--name-only", "--diff-filter=d", "-z"], text=True)
        files = [f for f in files.split("\0") if f]
    bad = [f for f in files if has_headlines(f)]
    for f in bad:
        print(f"::error::{f} holds headline text and this repo is public: keep the id, not the text")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
