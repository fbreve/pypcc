"""Read-only complete-bundle gate for unpublished PyPCC v1.5.0 assets.

Assembles/checks exactly four binary wheel pairs plus one core source tarball
from a single approved source Git commit. Never publishes or authorizes release.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from release_tools.audit_release_pair import build_manifest
from release_tools.audit_sdist_v150 import audit_sdist

MATRIX = (
    ("linux", "cp310"), ("linux", "cp312"),
    ("windows", "cp310"), ("windows", "cp312"),
)


def verify_part_inventory(part: Path, expected: set[str]) -> None:
    """No extra files, symbolic links or unexpected directories in a retained part."""
    entries = list(part.rglob("*"))
    if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in entries):
        raise RuntimeError("unsafe staged entry")
    actual = {p.relative_to(part).as_posix() for p in entries if p.is_file()}
    if actual != expected:
        raise RuntimeError(f"unexpected staged file inventory in {part.name}: "
                           f"missing={sorted(expected-actual)} extra={sorted(actual-expected)}")


def verify_staged_bundle(staged: Path, source_root: Path,
                         source_commit: str) -> dict:
    root = Path(staged)
    source = Path(source_root).resolve()
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise RuntimeError("invalid source Git SHA")
    actual = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != source_commit:
        raise RuntimeError("source checkout does not match pinned commit")

    expected_parts = {
        f"unpublished-v1.5.0-part-{plat}-{abi}-{source_commit}"
        for plat, abi in MATRIX
    }
    sdist_part = f"unpublished-v1.5.0-part-sdist-{source_commit}"
    expected_parts.add(sdist_part)
    actual_parts = {p.name for p in root.iterdir()}
    if any(not p.is_dir() or p.is_symlink() for p in root.iterdir()):
        raise RuntimeError("unexpected non-directory staging entry")
    if actual_parts != expected_parts:
        raise RuntimeError(
            f"incomplete or unexpected 5-part staging bundle: "
            f"missing={sorted(expected_parts-actual_parts)} "
            f"unexpected={sorted(actual_parts-expected_parts)}"
        )

    source_dir = root / sdist_part
    archive_dir = source_dir / "sdist-stage"
    sdists = list(archive_dir.glob("*.tar.gz"))
    if len(sdists) != 1:
        raise RuntimeError("expected exactly one sdist in source stage")
    sdist = sdists[0]
    verify_part_inventory(source_dir, {
        f"sdist-stage/{sdist.name}", "sdist-audit/sdist-manifest.json",
        "sdist-audit/sdist-SHA256SUMS.txt",
    })
    current_sdist = audit_sdist(sdist, source)
    current_sdist["source_commit"] = source_commit
    original_sdist = json.loads(
        (source_dir / "sdist-audit/sdist-manifest.json").read_text(encoding="utf-8")
    )
    if original_sdist != current_sdist:
        raise RuntimeError("source tarball differs from staged audit manifest")
    expected_sdist_sum = (
        f"{current_sdist['sha256']}  {current_sdist['filename']}\n"
    )
    if ((source_dir / "sdist-audit/sdist-SHA256SUMS.txt")
            .read_text(encoding="ascii") != expected_sdist_sum):
        raise RuntimeError("source tarball SHA256SUMS mismatch")

    package_infos = []
    # Paths are relative to the root of the downloaded COMPLETE artifact,
    # not to the manifest directory; they work with sha256sum -c from that root.
    checksum_lines = [
        f"{current_sdist['sha256']}  staged/{sdist.relative_to(root).as_posix()}\n"
    ]
    for platform, abi in MATRIX:
        part = root / f"unpublished-v1.5.0-part-{platform}-{abi}-{source_commit}"
        cores = list((part / "core-wheels").glob("*.whl"))
        observers = list((part / "observer-wheels").glob("*.whl"))
        if len(cores) != 1 or len(observers) != 1:
            raise RuntimeError(f"incomplete binary wheel pair: {platform}/{abi}")
        verify_part_inventory(part, {
            f"core-wheels/{cores[0].name}",
            f"observer-wheels/{observers[0].name}",
            "release-audit/manifest.json", "release-audit/SHA256SUMS.txt",
        })
        inspected = build_manifest(
            source, source_commit, cores[0], observers[0], abi, platform
        )
        original = json.loads(
            (part / "release-audit/manifest.json").read_text(encoding="utf-8")
        )
        if inspected != original:
            raise RuntimeError(f"binary manifest mismatch: {platform}/{abi}")
        actual_checksums = "".join(
            f"{a['sha256']}  {a['filename']}\n" for a in inspected["artifacts"]
        )
        if ((part / "release-audit/SHA256SUMS.txt")
                .read_text(encoding="ascii") != actual_checksums):
            raise RuntimeError(f"binary wheel checksum mismatch: {platform}/{abi}")
        package_infos.append({
            "platform": platform,
            "python_abi": abi,
            "artifacts": inspected["artifacts"],
        })
        for entry, path in zip(inspected["artifacts"], (cores[0], observers[0])):
            checksum_lines.append(
                f"{entry['sha256']}  staged/{path.relative_to(root).as_posix()}\n"
            )

    return {
        "schema": "pypcc-v1.5.0-complete-retention-bundle/v1",
        "release_approved": False,
        "source_commit": source_commit,
        "version": "1.5.0",
        "sdist": current_sdist,
        "wheel_pairs": package_infos,
        "file_count": 9,
        "sha256sums": "".join(checksum_lines),
        "limitations": [
            "Only temporary Actions artifact retention; not public release",
            "Release publication and post-download verification remain STOP",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--staged", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--source-commit", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = verify_staged_bundle(a.staged, a.source_root, a.source_commit)
    a.output.mkdir(parents=True, exist_ok=True)
    sums = report.pop("sha256sums")
    (a.output / "COMPLETE-SHA256SUMS.txt").write_text(sums, encoding="ascii")
    (a.output / "complete-manifest.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print("COMPLETE_NINE_ARCHIVES_AUDIT_PASS " +
          json.dumps({"source_commit": report["source_commit"],
                      "artifact_count": report["file_count"],
                      "release_approved": False}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
