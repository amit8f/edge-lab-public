import json

from core import lock as L


def _tree(root, files):
    for k, v in files.items():
        p = root / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(v)


BASE = {"core/stats.py": "a", "tracks/x.py": "b", "research/prereg/X.md": "plan\n",
        "research/IDEAS.md": "| ID | x |\n|---|---|\n| X1 | one |\n| X2 | two |\n"}


def test_free_change_passes(tmp_path):
    b, h = tmp_path / "b", tmp_path / "h"
    _tree(b, BASE)
    _tree(h, {**BASE, "tracks/x.py": "changed", "research/prereg/X.md": "plan\nAmendment 1\n",
              "research/prereg/NEW.md": "new", "research/IDEAS.md": BASE["research/IDEAS.md"].replace("one", "FAILED")
              + "| X3 | three |\n"})
    assert L.check_pr(b, h) == []


def test_locked_plan_and_rows_fail_unless_labelled(tmp_path):
    b, h = tmp_path / "b", tmp_path / "h"
    _tree(b, BASE)
    _tree(h, {**BASE, "core/stats.py": "weaker", "research/prereg/X.md": "rewritten\n",
              "research/IDEAS.md": "| ID | x |\n|---|---|\n| X1 | one |\n", "lab/new.py": "x"})
    probs = L.check_pr(b, h)
    assert any("core/stats.py" in p for p in probs)
    assert any("lab/new.py" in p for p in probs)
    assert any("X.md" in p for p in probs)
    assert any("X2" in p for p in probs)
    assert L.check_pr(b, h, labels=["scoring-change"]) == []


def test_write_verify_and_hash(tmp_path, monkeypatch):
    _tree(tmp_path, {"core/stats.py": "a", "auto/decide3.py": "d", "lab/run.py": "r"})
    monkeypatch.chdir(tmp_path)
    assert L.verify(".") == ["eval/LOCK.json missing"]
    assert L.main(["--write"]) == 0
    h = L.lock_hash(".")
    assert L.verify(".") == [] and L.status(".")["ok"] and len(h) == 16
    (tmp_path / "lab" / "run.py").write_text("changed")
    assert L.verify(".") == ["lab/run.py"]
    assert set(json.loads((tmp_path / "eval/LOCK.json").read_text())["files"]) == {"core/stats.py", "auto/decide3.py",
                                                                                     "lab/run.py"}


def test_repo_lock_is_current():
    assert L.verify(".") == []
