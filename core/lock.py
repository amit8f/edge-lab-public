"""Scoring lock (LOCK1, research/prereg/LOCK1.md): the code and rules that score experiments are frozen.

eval/LOCK.json holds the SHA-256 of every locked file; lock_hash() is one hash of that manifest, recorded with every
scored result so a result made under a different scorer can be told apart. check_pr() is run by
.github/workflows/lock-check.yml from the BASE branch's copy of this file (pull_request_target, head code never runs):
  - a locked file changed (or added/removed under a locked pattern) -> fail unless the PR has the owner's label;
  - a registered prereg file edited other than by appending -> fail unless labelled;
  - an IDEAS.md row (idea id) removed -> fail unless labelled.
Usage: python -m core.lock --write | --verify | --pr BASE_DIR HEAD_DIR [--labels a,b]
"""
import argparse
import fnmatch
import hashlib
import json
import sys
from pathlib import Path

LABEL = "scoring-change"
LOCK_FILE = "eval/LOCK.json"
LOCKED = [
    "core/stats.py", "core/costs.py", "core/ledger.py", "core/lock.py", "config/risk.yaml",
    "auto/harness*.py", "auto/decide*.py", "lab/*.py",
    "research/PROTOCOL.md", LOCK_FILE, ".github/CODEOWNERS", ".github/workflows/lock-check.yml",
]
APPEND_ONLY = "research/prereg/*.md"
IDEAS = "research/IDEAS.md"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def locked_files(root="."):
    root = Path(root)
    out = set()
    for pat in LOCKED:
        if pat == LOCK_FILE:
            continue
        out |= {p.relative_to(root).as_posix() for p in root.glob(pat) if p.is_file()}
    return sorted(out)


def manifest(root="."):
    return {f: _sha(Path(root) / f) for f in locked_files(root)}


def lock_hash(root="."):
    """Hash of the committed manifest (what results record). None if there is no lock file."""
    p = Path(root) / LOCK_FILE
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


def verify(root="."):
    """[] when every locked file matches eval/LOCK.json, else the paths that differ (added, removed or changed)."""
    p = Path(root) / LOCK_FILE
    if not p.exists():
        return ["eval/LOCK.json missing"]
    want, have = json.loads(p.read_text())["files"], manifest(root)
    return sorted(f for f in set(want) | set(have) if want.get(f) != have.get(f))


def status(root="."):
    bad = verify(root)
    return {"hash": lock_hash(root), "ok": not bad, "differs": bad[:20], "files": len(locked_files(root))}


def _is_locked(path):
    return any(fnmatch.fnmatch(path, pat) for pat in LOCKED)


def _rows(text):
    ids = set()
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if line.startswith("|") and len(cells) > 2 and cells[1] and not set(cells[1]) <= set("-: ") and cells[1] != "#":
            ids.add(cells[1])
    return ids


def check_pr(base, head, labels=()):
    """Problems a PR from BASE_DIR to HEAD_DIR would cause; [] means it passes. Reads files only."""
    if LABEL in labels:
        return []
    base, head = Path(base), Path(head)
    probs = []
    names = {p.relative_to(r).as_posix() for r in (base, head) for p in r.rglob("*")
             if p.is_file() and ".git" not in p.relative_to(r).parts}
    for f in sorted(names):
        b, h = base / f, head / f
        bb = b.read_bytes() if b.exists() else None
        hb = h.read_bytes() if h.exists() else None
        if bb == hb:
            continue
        if _is_locked(f):
            probs.append(f"locked file changed: {f}")
        elif fnmatch.fnmatch(f, APPEND_ONLY) and bb is not None and (hb is None or not hb.startswith(bb)):
            probs.append(f"registered plan edited, not appended: {f}")
        elif f == IDEAS and bb is not None:
            gone = _rows(bb.decode("utf-8", "replace")) - _rows((hb or b"").decode("utf-8", "replace"))
            if gone:
                probs.append(f"IDEAS.md rows removed: {', '.join(sorted(gone)[:10])}")
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--pr", nargs=2, metavar=("BASE", "HEAD"))
    ap.add_argument("--labels", default="")
    a = ap.parse_args(argv)
    if a.write:
        Path(LOCK_FILE).parent.mkdir(exist_ok=True)
        Path(LOCK_FILE).write_text(json.dumps({"files": manifest()}, indent=1, sort_keys=True) + "\n")
        print(lock_hash())
        return 0
    if a.verify:
        bad = verify()
        print(json.dumps(status()))
        return 1 if bad else 0
    if a.pr:
        probs = check_pr(*a.pr, labels=[x for x in a.labels.split(",") if x])
        for p in probs:
            print(p)
        if probs:
            print(f"\nThese need the owner's '{LABEL}' label (research/prereg/LOCK1.md).")
        return 1 if probs else 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
