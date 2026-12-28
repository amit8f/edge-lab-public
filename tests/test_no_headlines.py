"""No headline text in the public repo (deploy/no_headlines.py)."""
import json
import subprocess
from pathlib import Path

from deploy import no_headlines as g

JOBS = ("n1-screen", "study", "nx3-study", "m6-screen", "sector1", "dir-llm", "llmq1")


def test_finds_text_but_not_ids_or_counts(tmp_path):
    def f(name, text):
        (tmp_path / name).write_text(text)
        return str(tmp_path / name)
    assert g.has_headlines(f("a.json", json.dumps({"x": [{"headline": "Acme falls"}]})))
    assert g.has_headlines(f("a.jsonl", '{"k": 1}\n{"title": "Acme falls"}\n'))
    assert g.has_headlines(f("a.csv", "id,headline\n1,Acme falls\n"))
    assert g.main([f("b.json", json.dumps({"headline": 3, "headline_id": "7"})), f("b.csv", "id,headline_t\n1,2\n")]) == 0
    assert g.main([str(tmp_path / "a.csv")]) == 1


def test_no_committed_result_holds_headline_text():
    files = subprocess.check_output(["git", "ls-files", "research", "models", "config"], text=True).split("\n")
    assert [f for f in files if f and Path(f).exists() and g.has_headlines(f)] == []


def test_jobs_that_read_headlines_check_before_committing():
    for j in JOBS:
        t = Path(f".github/workflows/{j}.yml").read_text()
        add = t.rindex("git add research/results")
        assert "python3 deploy/no_headlines.py" in t[add:t.index("git commit", add)], j
