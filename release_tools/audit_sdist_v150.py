"""Audit the UNPUBLISHED PyPCC 1.5.0 core source distribution.

Checks identity and exact reviewed source bytes, not code signing, reproducible
builds, wheel provenance or publication approval. Uses only Python stdlib.
"""
from __future__ import annotations

import argparse
from email.parser import Parser
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile

VERSION = "1.5.0"
NATIVE_BLOB = "021c9a2c34f912e0d8382f05d0e21b9713ffd5fc"
PREFIX = f"pcc_step-{VERSION}"
REQUIRED_SOURCE = (
    "VERSION", "LICENSE", "README.md", "MANIFEST.in",
    "pyproject.toml", "setup.py",
    "pcc.py", "pcc_step.pyx", "pcc_metrics.py", "pcc_graph.py",
    "pcc_numpy.py", "pcc_numba.py", "pcc_validation.py",
    "pcc_observation.py",
    "pcc_observation_support/__init__.py",
    "pcc_observation_support/cython_compat.py",
    "pcc_observation_support/live_cython_milestones.py",
    "pcc_observation_support/live_milestones.py",
    "pcc_observation_support/live_numba_milestones.py",
    "pcc_observation_support/live_numpy_milestones.py",
)
MAX_FILE_SIZE = 64 * 1024 * 1024
MAX_TOTAL_SIZE = 256 * 1024 * 1024
MAX_ENTRIES = 5000


def git_blob(contents: bytes) -> str:
    canonical = contents.replace(b"\r\n", b"\n")
    if b"\r" in canonical:
        raise RuntimeError("native source has unsupported newline bytes")
    return hashlib.sha1(
        b"blob " + str(len(canonical)).encode("ascii") + b"\0" + canonical
    ).hexdigest()


def audit_sdist(path: Path, source_root: Path) -> dict:
    path = Path(path)
    root = Path(source_root).resolve()
    if path.name != f"{PREFIX}.tar.gz":
        raise RuntimeError("unexpected sdist filename or package version")
    if (root / "VERSION").read_text(encoding="utf-8").strip() != VERSION:
        raise RuntimeError("sdist source checkout VERSION mismatch")
    if git_blob((root / "pcc_step.pyx").read_bytes()) != NATIVE_BLOB:
        raise RuntimeError("unreviewed native source blob")
    with tarfile.open(path, mode="r:gz") as archive:
        members = archive.getmembers()
        if len(members) > MAX_ENTRIES:
            raise RuntimeError("too many archive entries")
        regular = {}
        unpacked_size = 0
        for m in members:
            name = m.name
            if name == PREFIX and m.isdir():
                continue  # setuptools may write a root directory entry
            if ("\\" in name or name.startswith("/") or
                    any(p in (".", "..", "") for p in name.split("/")) or
                    not name.startswith(PREFIX + "/")):
                raise RuntimeError("unsafe or unexpected sdist member path")
            if not (m.isfile() or m.isdir()):
                raise RuntimeError("sdist links and special files are forbidden")
            if m.isdir():
                continue
            if name in regular:
                raise RuntimeError("duplicate sdist member")
            if m.size > MAX_FILE_SIZE:
                raise RuntimeError("oversized sdist member")
            unpacked_size += m.size
            if unpacked_size > MAX_TOTAL_SIZE:
                raise RuntimeError("excessive uncompressed sdist size")
            if m.name.startswith(PREFIX + "/.git/") or "/.cache/" in name:
                raise RuntimeError("sdist contains internal build files")
            f = archive.extractfile(m)
            if f is None:
                raise RuntimeError("cannot read regular member")
            contents = f.read()
            if len(contents) != m.size:
                raise RuntimeError("sdist content size mismatch")
            regular[name] = contents

        missing = [name for name in REQUIRED_SOURCE
                   if f"{PREFIX}/{name}" not in regular]
        if missing:
            raise RuntimeError("missing required sdist source: " + ", ".join(missing))
        for name in REQUIRED_SOURCE:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError("invalid expected source path")
            expected = (root / name).read_bytes()
            if regular[f"{PREFIX}/{name}"] != expected:
                raise RuntimeError(f"sdist source differs from checkout: {name}")
        if regular[f"{PREFIX}/VERSION"].strip() != VERSION.encode():
            raise RuntimeError("sdist includes wrong VERSION")
        if not regular[f"{PREFIX}/LICENSE"].startswith(b"MIT License\n"):
            raise RuntimeError("sdist lacks expected MIT LICENSE")
        metadata_path = f"{PREFIX}/PKG-INFO"
        if metadata_path not in regular:
            raise RuntimeError("missing PKG-INFO")
        meta = Parser().parsestr(regular[metadata_path].decode("utf-8"))
        norm_name = re.sub(r"[-_.]+", "-", meta.get("Name", "")).lower()
        if (norm_name, meta.get("Version")) != ("pcc-step", VERSION):
            raise RuntimeError("invalid PKG-INFO name/version")

    return {
        "schema": "pypcc-v1.5.0-core-sdist/v1",
        "release_approved": False,
        "distribution": "pcc_step",
        "version": VERSION,
        "filename": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
        "source_members_verified": list(REQUIRED_SOURCE),
        "native_git_blob": NATIVE_BLOB,
        "source_file_count": len(regular),
        "limitations": [
            "Candidate artifact only; no release, signing or publication authorization",
            "SHA-256 identifies these exact bytes but does not authenticate their origin",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--source-commit", required=True)
    p.add_argument("--sdist-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_commit):
        raise RuntimeError("expected a full source commit SHA-1")
    actual = subprocess.check_output(
        ["git", "-C", str(args.source_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual != args.source_commit:
        raise RuntimeError("archive source checkout commit differs from approved SHA")
    tarballs = list(args.sdist_dir.glob("*.tar.gz"))
    if len(tarballs) != 1:
        raise RuntimeError("expected exactly one core source distribution")
    info = audit_sdist(tarballs[0], args.source_root)
    info["source_commit"] = actual
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "sdist-manifest.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output / "sdist-SHA256SUMS.txt").write_text(
        f"{info['sha256']}  {info['filename']}\n", encoding="ascii",
    )
    print("CORE_SDIST_AUDIT_PASS " + json.dumps(info, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
