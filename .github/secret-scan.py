"""Gitleaks for a PR commit range, staged patch or one-time history audit."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

# Debian gitleaks_8.26.0-1+b2_amd64.deb. Snapshot survives package rotation.
URL = "https://snapshot.debian.org/file/ceec5d6e9b02534f1792534a23b50410bf6ab2ef"
PACKAGE = "9f2675f277826610b6fa70eb44327d2f5336e3550d1de632019fc4ae907eba7a"
BINARY = "d2195d6a1ef178d02d1da99f1057b1d89d7c02691b42e5c2248479b86f727a60"
CACHE = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "secret-scan" / BINARY
BASELINE = ".github/secret-scan.baseline"
SHA = r"[0-9a-f]{40}"


def fetch():
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE.parent) as tmp:
        package = Path(tmp) / "gitleaks.deb"
        sp.run(["curl", "-q", "-fsSL", "--proto", "=https", "--retry", "2",
                "--max-time", "45", "-o", package, URL], check=True, capture_output=True)
        if hashlib.sha256(package.read_bytes()).hexdigest() != PACKAGE:
            sys.exit("Gitleaks package checksum mismatch")
        sp.run(["dpkg-deb", "-x", package, tmp], check=True, capture_output=True)
        (Path(tmp) / "usr/bin/gitleaks").replace(CACHE)


def git(*args):
    return sp.check_output(["git", *args], stderr=sp.DEVNULL).decode().strip()


def baseline(text):
    allowed = set()
    for line in text.splitlines():
        fingerprint, _, reason = line.partition("\t")
        if not re.fullmatch(SHA + r":.+:[\w-]+:[1-9]\d*", fingerprint) or not reason.strip():
            sys.exit("Expected an exact commit fingerprint and a tab-separated reason")
        allowed.add(fingerprint)
    return allowed


def inputs(args):
    if args == ["staged"]:
        return ["--staged", "--pre-commit"], set()
    if git("rev-parse", "--is-shallow-repository") != "false":
        sys.exit("Secret scan requires complete ancestry")
    opts = "--log-opts=--no-ext-diff --no-textconv --diff-merges=first-parent "
    if args == ["history"]:
        if not git("rev-list", "-1", "--remotes=origin"):
            sys.exit("No origin history to scan")
        return [opts + "--full-history --remotes=origin --tags"], baseline(Path(BASELINE).read_text())
    if len(args) != 2 or not all(re.fullmatch(SHA, rev) for rev in args):
        sys.exit("Expected fetch, staged, history or BASE_SHA HEAD_SHA")
    base, head = args
    git("merge-base", base, head)
    # Only the base can grant an exception. No baseline yet on the introducing PR.
    text = git("show", base + ":" + BASELINE) if git("ls-tree", base, "--", BASELINE) else ""
    return [opts + base + ".." + head], baseline(text)


def main(args):
    if args == ["fetch"]:
        fetch()
    if not CACHE.is_file() or hashlib.sha256(CACHE.read_bytes()).hexdigest() != BINARY:
        sys.exit("Missing or incorrect Gitleaks binary. Run the documented fetch step.")
    if args == ["fetch"]:
        print("Gitleaks package and binary verified")
        return
    flags, allowed = inputs(args)
    # Gitleaks also reads a source-root ignore file even with an explicit ignore path.
    if os.path.lexists(".gitleaksignore"):
        sys.exit("Source-root ignores are forbidden. Use reviewed fingerprints only.")
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "defaults.toml"
        config.write_text("[extend]\nuseDefault = true\n")
        # Keep both streams private, including errors, filenames, commit text and reports.
        result = sp.run([CACHE, "git", "--config", config, "--ignore-gitleaks-allow",
                         "--redact=100", "--exit-code=42", "--no-banner", "--log-level=error",
                         "--report-format=json", "--report-path=-", *flags], capture_output=True)
    rows = json.loads(result.stdout)
    if (not isinstance(rows, list) or result.stderr or any(r["Secret"] != "REDACTED" for r in rows) or
            result.returncode != (42 if rows else 0)):
        sys.exit("Gitleaks scan incomplete")
    new = [r for r in rows if r["Fingerprint"] not in allowed]
    print(f"Gitleaks: {len(rows)} matches, {len(new)} unapproved")
    if new:
        for row in new:
            commit = row["Commit"] or "staged"
            if re.fullmatch(SHA + "|staged", commit):
                print(f"{commit} line {int(row['StartLine'])} (details withheld)")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, TypeError, KeyError, sp.SubprocessError):
        sys.exit("Secret scan failed to read Git, scanner or report. Details withheld.")
