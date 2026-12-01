"""Audit one core/optional Cython wheel pair for a pinned UNPUBLISHED release build.

Read-only against wheels. Outputs hashes to a local directory; never uploads,
tags, signs, merges, publishes, or runs scientific datasets.
"""
from __future__ import annotations

import argparse
import base64
import csv
from email.parser import Parser
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

VERSION = "1.5.0"
SOURCE_BLOB = "021c9a2c34f912e0d8382f05d0e21b9713ffd5fc"
DISTRIBUTIONS = {
    "pcc_step": ("pcc-step", "pcc_step"),
    "pypcc_live_cython": ("pypcc-live-cython", "pcc_step_live_research"),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_blob(data: bytes) -> str:
    data = data.replace(b"\r\n", b"\n")
    if b"\r" in data:
        raise RuntimeError("source has unsupported line endings")
    return hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    ).hexdigest()


def _validate_platform(tag: str, platform: str) -> None:
    pieces = tag.split(".")
    if platform == "linux":
        if not pieces or any(
            not p.startswith(("manylinux2014_x86_64", "manylinux_2_"))
            or not p.endswith("_x86_64") for p in pieces
        ):
            raise RuntimeError(f"non-manylinux or wrong architecture: {tag}")
    elif platform == "windows":
        if pieces != ["win_amd64"]:
            raise RuntimeError(f"wrong Windows architecture: {tag}")
    else:
        raise RuntimeError(f"unsupported target platform: {platform}")


def audit_wheel(path: Path, distribution: str, py_tag: str,
                platform: str, license_bytes: bytes) -> dict:
    """Validate exact CPython ABI, RECORD, license and native extension."""
    path = Path(path)
    if distribution not in DISTRIBUTIONS or py_tag not in ("cp310", "cp312"):
        raise RuntimeError("unsupported distribution or CPython ABI")
    normalized_name, extension = DISTRIBUTIONS[distribution]
    pattern = rf"{distribution}-{VERSION}-(cp310|cp312)-\1-(.+)\.whl"
    match = re.fullmatch(pattern, path.name)
    if not match or match.group(1) != py_tag:
        raise RuntimeError(f"wheel name/version/ABI mismatch: {path.name}")
    platform_tag = match.group(2)
    _validate_platform(platform_tag, platform)
    prefix = f"{distribution}-{VERSION}.dist-info/"
    with zipfile.ZipFile(path, "r") as archive:
        entries = [e.filename for e in archive.infolist() if not e.is_dir()]
        if len(entries) != len(set(entries)):
            raise RuntimeError("duplicate wheel entries")
        if any(n.startswith("/") or ".." in n.split("/") for n in entries):
            raise RuntimeError("unsafe wheel member path")
        for n in (prefix + "METADATA", prefix + "WHEEL", prefix + "RECORD"):
            if n not in entries:
                raise RuntimeError("missing required wheel metadata: " + n)
        meta = Parser().parsestr(archive.read(prefix + "METADATA").decode())
        name = re.sub(r"[-_.]+", "-", meta.get("Name", "")).lower()
        if (name, meta.get("Version")) != (normalized_name, VERSION):
            raise RuntimeError("invalid distribution metadata")
        wheel = Parser().parsestr(archive.read(prefix + "WHEEL").decode())
        tags = wheel.get_all("Tag", [])
        if not tags or wheel.get("Root-Is-Purelib", "").lower() != "false":
            raise RuntimeError("wheel must have compiled native ABI")
        for tag in tags:
            if not tag.startswith(py_tag + "-" + py_tag + "-"):
                raise RuntimeError("wheel metadata ABI mismatch")
            _validate_platform(tag.split("-", 2)[2], platform)
        licenses = [n for n in entries
                    if n.startswith(prefix) and Path(n).name == "LICENSE"]
        if len(licenses) != 1 or archive.read(licenses[0]) != license_bytes:
            raise RuntimeError("missing or mismatched project MIT LICENSE")
        native = [n for n in entries
                  if n.startswith(extension + ".") and
                  n.endswith((".so", ".pyd")) and "/" not in n]
        if len(native) != 1:
            raise RuntimeError("exactly one correct native extension required")
        forbidden = "pcc_step_live_research." if distribution == "pcc_step" else "pcc_step."
        if any(n.startswith(forbidden) and n.endswith((".so", ".pyd"))
               for n in entries):
            raise RuntimeError("core and observer extension must remain isolated")
        if distribution == "pypcc_live_cython":
            if any(n != native[0] and not n.startswith(prefix) for n in entries):
                raise RuntimeError("observer wheel contains unrelated files")
        raw_rows = archive.read(prefix + "RECORD").decode("utf-8")
        listed = set()
        for row in csv.reader(io.StringIO(raw_rows)):
            if len(row) != 3 or row[0] in listed or row[0] not in entries:
                raise RuntimeError("invalid RECORD row")
            filename, encoded, size = row
            listed.add(filename)
            if filename == prefix + "RECORD":
                if encoded or size:
                    raise RuntimeError("RECORD self-hash must be empty")
                continue
            data = archive.read(filename)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
            expected = "sha256=" + digest.rstrip(b"=").decode("ascii")
            if encoded != expected or size != str(len(data)):
                raise RuntimeError(f"invalid RECORD checksum or length: {filename}")
        if listed != set(entries):
            raise RuntimeError("incomplete RECORD entries")
        extension_hash = sha256(archive.read(native[0]))
    return {
        "distribution": normalized_name,
        "version": VERSION,
        "filename": path.name,
        "sha256": sha256(path.read_bytes()),
        "size_bytes": path.stat().st_size,
        "native_extension": native[0],
        "native_sha256": extension_hash,
        "abi": py_tag,
        "platform_tag": platform_tag,
        "license_verified": True,
    }


def build_manifest(source_root: Path, source_commit: str, core: Path,
                   observer: Path, python_tag: str, platform: str) -> dict:
    source_root = Path(source_root).resolve()
    if not re.fullmatch("[0-9a-f]{40}", source_commit):
        raise RuntimeError("source commit must be a full 40-character Git SHA")
    actual = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != source_commit:
        raise RuntimeError("checkout source commit does not match requested source")
    if (source_root / "VERSION").read_text(encoding="utf-8").strip() != VERSION:
        raise RuntimeError("unexpected core VERSION")
    if source_blob((source_root / "pcc_step.pyx").read_bytes()) != SOURCE_BLOB:
        raise RuntimeError("unreviewed native source blob")
    license_bytes = (source_root / "LICENSE").read_bytes()
    if not license_bytes.startswith(b"MIT License\n"):
        raise RuntimeError("unexpected project license")
    entries = [
        audit_wheel(core, "pcc_step", python_tag, platform, license_bytes),
        audit_wheel(observer, "pypcc_live_cython", python_tag, platform, license_bytes),
    ]
    if entries[0]["filename"] == entries[1]["filename"]:
        raise RuntimeError("core and observer must be different distributions")
    return {
        "schema": "pypcc-v1.5.0-retained-wheel-pair/v1",
        "release_approved": False,
        "source_commit": source_commit,
        "native_source_git_blob": SOURCE_BLOB,
        "version": VERSION,
        "python_abi": python_tag,
        "platform": platform,
        "artifacts": entries,
        "limitations": [
            "A verified wheel pair is not a signed binary or a publication approval",
            "GitHub Actions artifacts expire and are not permanent release storage",
            "No scientific P2-08 fits or unrelated platform/ABI certification",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--source-commit", required=True)
    p.add_argument("--core-dir", type=Path, required=True)
    p.add_argument("--observer-dir", type=Path, required=True)
    p.add_argument("--python-abi", choices=("cp310", "cp312"), required=True)
    p.add_argument("--platform", choices=("linux", "windows"), required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cores = list(a.core_dir.glob("*.whl"))
    observers = list(a.observer_dir.glob("*.whl"))
    if len(cores) != 1 or len(observers) != 1:
        raise RuntimeError("exactly one core and one observer wheel required")
    report = build_manifest(
        a.source_root, a.source_commit, cores[0], observers[0],
        a.python_abi, a.platform,
    )
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "manifest.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    checksum_lines = "".join(
        f"{v['sha256']}  {v['filename']}\n" for v in report["artifacts"]
    )
    (a.output / "SHA256SUMS.txt").write_text(checksum_lines, encoding="ascii")
    print("RETAINED_PAIR_AUDIT_PASS " + json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
