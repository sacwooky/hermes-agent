"""Exercise the exact CI and hook commands in a temporary repository."""
from pathlib import Path
import os
import shutil
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCAN = ["python3", "-I", ".github/secret-scan.py"]
FAKE = "ghp_" + "VR4FakeOnly" * 3 + "123"


def check(cmd, status=0, expected=b""):
    result = sp.run(cmd, cwd=repo, capture_output=True)
    output = result.stdout + result.stderr
    if FAKE.encode() in output or b"VR4FakeOnly" in output:
        raise AssertionError("scanner exposed fixture text")
    if result.returncode != status or expected not in output:
        raise AssertionError(f"expected status {status} and {expected!r}, got {result.returncode}")
    return result.stdout.decode().strip()


def git(*args):
    return check(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid",
                  "-c", "commit.gpgsign=false", *args])


def commit():
    git("add", ".")
    git("commit", "-qm", "fixture")
    return git("rev-parse", "HEAD")


with tempfile.TemporaryDirectory() as tmp:
    repo = Path(tmp)
    git("init", "-q")
    git("config", "core.hooksPath", "/dev/null")
    (repo / ".github").mkdir()
    shutil.copy(ROOT / SCAN[-1], repo / SCAN[-1])
    base = commit()
    hook = [ROOT / ".githooks/pre-commit"]
    file = repo / "fixture.txt"
    file.write_text("clean\n")
    git("add", ".")
    check(hook, 0, b"0 matches")
    clean = commit()
    check([*SCAN, base, clean], 0, b"0 matches")
    check([*SCAN, "0" * 40, clean], 1, b"failed")
    check([*SCAN, "history"], 1, b"No origin")
    file.write_text(FAKE + " # gitleaks:allow\n")
    git("add", ".")
    file.write_text("unstaged clean\n")
    check(hook, 1, b"1 unapproved")
    git("commit", "-qm", "planted")
    planted = git("rev-parse", "HEAD")
    check([*SCAN, base, planted], 1, b"1 unapproved")
    removed = commit()
    check([*SCAN, base, removed], 1, b"1 unapproved")
    print("PASS clean, staged-only, planted and subsequently removed key, redacted output")

    # Replay against a base containing only this exact exception.
    git("checkout", "-q", "--detach", base)
    policy = repo / ".github/secret-scan.baseline"
    entry = planted + ":fixture.txt:github-pat:1\tSynthetic scanner regression fixture\n"
    policy.write_text(entry)
    allowed = commit()
    git("update-ref", "refs/remotes/origin/main", removed)
    check([*SCAN, "history"], 0, b"1 matches, 0 unapproved")
    check([*SCAN, allowed, planted], 0, b"1 matches, 0 unapproved")
    check([*SCAN, base, allowed], 0, b"0 matches")
    policy.write_text(entry.replace(":1\t", ":2\t"))
    wrong = commit()
    check([*SCAN, "history"], 1, b"1 unapproved")
    check([*SCAN, wrong, planted], 1, b"1 unapproved")
    policy.write_text(entry.split("\t")[0])
    bad = commit()
    check([*SCAN, bad, planted], 1, b"reason")
    (repo / ".gitleaksignore").write_text(entry.split("\t")[0])
    check([*SCAN, base, planted], 1, b"forbidden")
    os.environ["XDG_CACHE_HOME"] = tmp
    check(hook, 1, b"Missing or incorrect")
    print("PASS exact fingerprint only, reason required, source ignores refused")
