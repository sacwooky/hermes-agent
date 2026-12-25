"""Update check against real git repositories (local remote, no network).

Mocked processes cannot show what a stopped ``git fetch`` leaves on disk, so
nothing here is mocked.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

import hermes_cli.banner as banner

# Passes the first bytes of the pack through, then stalls. Ignores SIGTERM so
# that only the final SIGKILL can end it.
_SLOW_UPLOAD_PACK = """#!{python}
import os, signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
upload = subprocess.Popen(["git-upload-pack", *sys.argv[1:]], stdout=subprocess.PIPE)
sent = 0
while chunk := os.read(upload.stdout.fileno(), 65536):
    if sent > 1_000_000:
        with open({marker!r}, "w") as f:
            f.write(str(os.getpid()))
        time.sleep(60)
    os.write(1, chunk)
    sent += len(chunk)
sys.exit(upload.wait())
"""


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: Path, name: str, content: bytes = b"x") -> str:
    (repo / name).write_bytes(content)
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", name)
    return _git(repo, "rev-parse", "HEAD")


def _object_files(clone: Path) -> set[str]:
    objects = clone / ".git" / "objects"
    return {str(p.relative_to(objects)) for p in objects.rglob("*")}


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """``author`` pushes to the bare ``remote``; ``clone`` is the install."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@example.invalid")

    remote, author, clone = (tmp_path / n for n in ("remote.git", "author", "clone"))
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    _git(tmp_path, "init", "-q", "-b", "main", str(author))
    _git(author, "remote", "add", "origin", remote.as_uri())
    _commit(author, "first")
    _commit(author, "second")
    _git(author, "push", "-q", "origin", "main")
    _git(tmp_path, "clone", "-q", remote.as_uri(), str(clone))
    return author, clone


def test_up_to_date_does_not_fetch(repos, tmp_path, monkeypatch):
    _, clone = repos
    before = _object_files(clone)
    trace = tmp_path / "trace"
    monkeypatch.setenv("GIT_TRACE", str(trace))

    assert banner._check_via_local_git(clone) == 0

    log = trace.read_text()
    assert "git ls-remote" in log
    assert "git fetch" not in log
    assert _object_files(clone) == before


def test_behind_fetches_only_main(repos):
    author, clone = repos
    _git(author, "switch", "-q", "-c", "other")
    other = _commit(author, "other")
    _git(author, "tag", "v-other")
    _git(author, "switch", "-q", "main")
    for name in ("a", "b", "c"):
        tip = _commit(author, name)
    _git(author, "tag", "v-main")
    _git(author, "push", "-q", "origin", "main", "other", "--tags")

    assert banner._check_via_local_git(clone) == 3

    assert _git(clone, "rev-parse", "origin/main") == tip
    assert _git(clone, "tag") == ""
    assert "other" not in _git(clone, "branch", "-r")
    missing = subprocess.run(["git", "cat-file", "-e", other], cwd=clone, capture_output=True)
    assert missing.returncode != 0
    _git(clone, "fsck", "--full", "--strict")
    files = _object_files(clone)
    assert not [f for f in files if f.endswith(".keep") or "tmp_" in f]

    # The pack was kept, so the next check has nothing left to download.
    assert banner._check_via_local_git(clone) == 3
    assert _object_files(clone) == files


@pytest.mark.skipif(os.name == "nt", reason="uses a POSIX upload-pack wrapper")
def test_fetch_timeout_leaves_nothing_behind(repos, tmp_path, monkeypatch):
    author, clone = repos
    old_tip = _git(clone, "rev-parse", "origin/main")
    _commit(author, "big", os.urandom(4_000_000))
    _git(author, "push", "-q", "origin", "main")

    marker = tmp_path / "stalled"
    wrapper = tmp_path / "slow-upload-pack"
    wrapper.write_text(_SLOW_UPLOAD_PACK.format(python=sys.executable, marker=str(marker)))
    wrapper.chmod(0o755)
    _git(clone, "config", "remote.origin.uploadpack", str(wrapper))
    monkeypatch.setattr(banner, "_UPDATE_FETCH_TIMEOUT_SECONDS", 3)
    before = _object_files(clone)

    # Falls back to the last known origin/main, like an offline check.
    assert banner._check_via_local_git(clone) == 0

    assert marker.exists(), "the fetch never reached the stalled download"
    assert _object_files(clone) == before
    assert _git(clone, "rev-parse", "origin/main") == old_tip
    assert not list((clone / ".git").rglob("*.lock"))
    pid = int(marker.read_text())
    deadline = time.monotonic() + 5
    while pid in psutil.pids() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert pid not in psutil.pids(), "a helper process outlived the check"


@pytest.mark.parametrize("age, expected", [(0, 0), (3600, 1)])
def test_leftover_fetch_dir_is_reused_only_when_stale(repos, age, expected):
    """A recent directory means another check is running; an old one is replaced."""
    author, clone = repos
    _commit(author, "new")
    _git(author, "push", "-q", "origin", "main")
    fetch_dir = clone / ".git" / "objects" / banner._UPDATE_FETCH_DIR
    fetch_dir.mkdir()
    (fetch_dir / "tmp_pack_dead").write_bytes(b"partial")
    os.utime(fetch_dir, (time.time() - age,) * 2)

    assert banner._check_via_local_git(clone) == expected
    assert fetch_dir.exists() == (expected == 0)


def test_shallow_clone_stays_shallow(repos, tmp_path):
    author, clone = repos
    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth", "1", _git(clone, "remote", "get-url", "origin"), str(shallow))
    assert banner._check_via_local_git(shallow) == 0

    for name in ("a", "b"):
        _commit(author, name)
    _git(author, "push", "-q", "origin", "main")

    assert banner._check_via_local_git(shallow) == banner.UPDATE_AVAILABLE_NO_COUNT
    assert _git(shallow, "rev-parse", "--is-shallow-repository") == "true"
    assert _git(shallow, "rev-list", "--count", "HEAD") == "1"
