"""deploy/cache_backup.sh with a stand-in `gh` that keeps releases as folders (no network)."""
import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKE = r'''#!/usr/bin/env python3
import os, shutil, sys
from pathlib import Path
R = Path(os.environ["FAKE_RELEASES"]); a = sys.argv[1:]
files = [x for x in a[2:] if os.path.isfile(x)]
if a[0] == "api":
    for d in sorted(R.iterdir()):
        if (d / "parts.sha256").exists():
            print(f"{d.stat().st_mtime_ns:020d} {d.name}")
elif a[1] == "create":
    (R / a[2]).mkdir()
    for f in files: shutil.copy(f, R / a[2])
elif a[1] == "upload":
    for f in files: shutil.copy(f, R / a[2])
elif a[1] == "download":
    for f in (R / a[2]).iterdir(): shutil.copy(f, a[a.index("--dir") + 1])
elif a[1] == "delete":
    shutil.rmtree(R / a[2])
'''


def run(tmp, mode, d, run_id="1", ok=True):
    (tmp / "bin").mkdir(exist_ok=True)
    (tmp / "rel").mkdir(exist_ok=True)
    gh = tmp / "bin" / "gh"
    gh.write_text(FAKE)
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp / 'bin'}:{os.environ['PATH']}", "FAKE_RELEASES": str(tmp / "rel"),
           "EVIDENCE_TOKEN": "x", "ALPACA_API_SECRET_KEY": "k", "GITHUB_RUN_ID": run_id, "PART_BYTES": "5000"}
    r = subprocess.run(["bash", str(ROOT / "deploy/cache_backup.sh"), mode, "nx3-v1", str(d)], env=env,
                       capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout


def test_round_trip_in_parts_and_only_two_copies_kept(tmp_path):
    src = tmp_path / "src" / "chart"
    src.mkdir(parents=True)
    data = os.urandom(12000)
    (src / "spy.bin").write_bytes(data)
    (tmp_path / "rel").mkdir()
    (tmp_path / "rel" / "cache-nx3-v1-extra-9").mkdir()             # another cache's copy is never touched
    (tmp_path / "rel" / "cache-nx3-v1-extra-9" / "parts.sha256").write_text("")
    for i in ("1", "2", "3"):
        run(tmp_path, "save", tmp_path / "src", i)
    kept = sorted(p.name for p in (tmp_path / "rel").iterdir())
    assert kept == ["cache-nx3-v1-2", "cache-nx3-v1-3", "cache-nx3-v1-extra-9"]
    assert len(list((tmp_path / "rel" / "cache-nx3-v1-3").glob("part.*"))) == 3
    assert data not in b"".join(p.read_bytes() for p in (tmp_path / "rel" / "cache-nx3-v1-3").iterdir())
    out = run(tmp_path, "restore", tmp_path / "back")
    assert "cache-nx3-v1-3" in out and (tmp_path / "back" / "chart" / "spy.bin").read_bytes() == data


def test_a_cut_off_copy_is_ignored_and_a_damaged_one_refused(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a").write_text("one")
    run(tmp_path, "save", src, "1")
    (tmp_path / "rel" / "cache-nx3-v1-2").mkdir()                    # no checksum file: the upload was cut off
    assert "cache-nx3-v1-1" in run(tmp_path, "restore", tmp_path / "back")
    (tmp_path / "rel" / "cache-nx3-v1-1" / "part.aa").write_bytes(b"broken")
    run(tmp_path, "restore", tmp_path / "back2", ok=False)
    assert not (tmp_path / "back2").exists()


def test_existing_cache_is_left_alone_and_nothing_is_not_an_error(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    run(tmp_path, "save", src, ok=False)                             # an empty cache never becomes a backup
    assert "no backup" in run(tmp_path, "restore", tmp_path / "back")
    (src / "a").write_text("mine")
    assert "already there" in run(tmp_path, "restore", src)
    assert (src / "a").read_text() == "mine"
