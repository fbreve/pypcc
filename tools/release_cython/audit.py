"""Offline wheel membership/tag audit and SHA-256 staging manifest.

Not a code signature, trusted binary attestation, or publication operation.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
NAME = "pypcc_live_cython"
EXPECTED_CORE = "1.5.0"
EXPECTED_VERSION = EXPECTED_CORE
SOURCE_BLOB = "021c9a2c34f912e0d8382f05d0e21b9713ffd5fc"
PATTERN = re.compile(
    rf"^{NAME}-{re.escape(EXPECTED_VERSION)}-(cp310|cp312)-\1-(.+)\.whl$"
)


def audit_one(path, expected_platform):
    match = PATTERN.fullmatch(path.name)
    if match is None:
        raise RuntimeError(f"unexpected Cython wheel filename/tag: {path.name}")
    py, platform_tag = match.groups()
    if expected_platform == "linux" and "manylinux" not in platform_tag:
        raise RuntimeError("Linux release wheel must carry a repaired manylinux tag")
    if expected_platform == "windows" and "win_amd64" not in platform_tag:
        raise RuntimeError("Windows wheel must carry an amd64 platform tag")

    with zipfile.ZipFile(path) as z:
        entries = z.namelist()
        compiled = [
            n for n in entries
            if n.startswith("pcc_step_live_research.")
            and n.endswith((".so", ".pyd"))
        ]
        if len(compiled) != 1:
            raise RuntimeError("wheel must contain exactly one observer extension")
        if any(
            n.startswith(("pcc_step.", "pcc.py", "pcc_observation.py", "experiments/"))
            or n.endswith((".pyx", ".c", ".cpp"))
            for n in entries
        ):
            raise RuntimeError("unexpected production or native source file in wheel")
        dist = f"{NAME}-{EXPECTED_VERSION}.dist-info/"
        for suffix in ("WHEEL", "METADATA", "RECORD"):
            if dist + suffix not in entries:
                raise RuntimeError(f"missing wheel metadata: {suffix}")
        license_members = [n for n in entries if n.startswith(dist) and Path(n).name == "LICENSE"]
        if len(license_members) != 1 or z.read(license_members[0]) != (ROOT / "LICENSE").read_bytes():
            raise RuntimeError("optional wheel lacks the exact project MIT LICENSE")
        metadata = z.read(dist + "METADATA").decode("utf-8")
        if "Name: pypcc-live-cython\n" not in metadata.replace("\r\n", "\n"):
            raise RuntimeError("wrong wheel distribution name")
        if f"Version: {EXPECTED_VERSION}" not in metadata:
            raise RuntimeError("wrong wheel distribution version")
        if any(
            not (n.startswith(dist) or n == compiled[0])
            for n in entries
        ):
            raise RuntimeError("unexpected non-metadata wheel member")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "filename": path.name,
        "sha256": digest,
        "size_bytes": path.stat().st_size,
        "python_abi": py,
        "platform_tag": platform_tag,
        "native_extension": compiled[0],
    }


def stage(directory, *, expected_platform=None):
    directory = Path(directory)
    if expected_platform is None:
        expected_platform = {"Linux": "linux", "Windows": "windows"}.get(
            platform.system()
        )
    if expected_platform not in ("linux", "windows"):
        raise RuntimeError("unsupported staging platform")

    wheels = sorted(directory.glob("*.whl"))
    if len(wheels) != 2:
        raise RuntimeError(f"expected exactly 2 CPython wheels, found {len(wheels)}")
    artifacts = [audit_one(path, expected_platform) for path in wheels]
    if {a["python_abi"] for a in artifacts} != {"cp310", "cp312"}:
        raise RuntimeError("expected CPython 3.10 and 3.12 wheels")
    sha_lines = "".join(
        f"{item['sha256']}  {item['filename']}\n" for item in artifacts
    )
    (directory / "SHA256SUMS.txt").write_text(sha_lines, encoding="ascii")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    record = {
        "schema": "pypcc-optional-cython-stage/v1",
        "publishable": False,
        "core_version": EXPECTED_CORE,
        "wheel_version": EXPECTED_VERSION,
        "source_git_blob_sha1": SOURCE_BLOB,
        "repository_commit": commit,
        "build_platform": platform.system(),
        "python_abi_targets": ["cp310", "cp312"],
        "artifacts": artifacts,
        "limitations": [
            "Staging only: no release or PyPI publication",
            "SHA-256 detects byte changes but does not authenticate provenance",
            "Portable Linux tags require cibuildwheel/auditwheel inspection",
            "No macOS, Python 3.11, Python 3.13, arm64 or cross-build certification",
            "Final-version candidate requires independent approval before publication",
        ],
    }
    (directory / "artifact-manifest.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("WHEEL_STAGE_AUDIT_PASS", len(wheels), expected_platform)
    for x in artifacts:
        print(x["sha256"], x["filename"])
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheelhouse")
    a = p.parse_args()
    stage(a.wheelhouse)
