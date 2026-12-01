"""Fail-closed audit for the integrated unpublished final-version wheel.

This checks the locally BUILT artifact's structure and hashes. It is not
proof of a signed supply chain, cross-platform ABI safety or a release.
"""
import argparse
import base64
import csv
from email.parser import Parser
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

DIST_NAME = "pypcc-live-cython"
DIST_VERSION = "1.5.0"
CORE_VERSION = "1.5.0"
ORIGINAL_SOURCE_BLOB = "021c9a2c34f912e0d8382f05d0e21b9713ffd5fc"


def blob_sha(data):
    canonical = data.replace(b"\r\n", b"\n")
    if b"\r" in canonical:
        raise RuntimeError("unexpected noncanonical source newline")
    header = b"blob " + str(len(canonical)).encode("ascii") + b"\0"
    return hashlib.sha1(header + canonical).hexdigest()


def check_wheel(wheel, source, core_version_file, source_commit, candidate_head_sha):
    wheel = Path(wheel)
    if not re.fullmatch(r'[a-f0-9]{40}', source_commit):
        raise RuntimeError('invalid source commit SHA-1')
    if not re.fullmatch(r'[a-f0-9]{40}', candidate_head_sha):
        raise RuntimeError('invalid candidate head SHA-1')
    if Path(core_version_file).read_text(encoding="utf-8").strip() != CORE_VERSION:
        raise RuntimeError("unreviewed core version; refusing staged wheel")
    if blob_sha(Path(source).read_bytes()) != ORIGINAL_SOURCE_BLOB:
        raise RuntimeError("original native Git blob mismatch")
    prefix = f"pypcc_live_cython-{DIST_VERSION}.dist-info/"
    with zipfile.ZipFile(wheel) as archive:
        info = [entry for entry in archive.infolist() if not entry.is_dir()]
        filenames = [entry.filename for entry in info]
        if len(filenames) != len(set(filenames)):
            raise RuntimeError("duplicate wheel entry")
        if any(name.startswith("/") or ".." in name.split("/") for name in filenames):
            raise RuntimeError("unsafe wheel member path")
        modules = [name for name in filenames if
                   name.startswith("pcc_step_live_research.")
                   and name.endswith((".so", ".pyd"))]
        if len(modules) != 1:
            raise RuntimeError("wheel must contain one isolated native extension")
        if any(name != modules[0] and not name.startswith(prefix)
               for name in filenames):
            raise RuntimeError("unexpected content alongside observer extension")
        license_members = [name for name in filenames
                           if name.startswith(prefix) and Path(name).name == "LICENSE"]
        original_license = Path(source).resolve().with_name("LICENSE")
        if (not original_license.is_file() or len(license_members) != 1
                or archive.read(license_members[0]) != original_license.read_bytes()):
            raise RuntimeError("missing or mismatched project MIT LICENSE in observer wheel")
        wheel_meta_path = prefix + "WHEEL"
        record_path = prefix + "RECORD"
        for name in (prefix + "METADATA", wheel_meta_path, record_path):
            if name not in filenames:
                raise RuntimeError("incomplete wheel metadata")
        m = Parser().parsestr(archive.read(prefix + "METADATA").decode("utf-8"))
        normalized_name = re.sub(r"[-_.]+", "-", m.get("Name", "")).lower()
        if (normalized_name, m.get("Version")) != (DIST_NAME, DIST_VERSION):
            raise RuntimeError("wheel package version/name mismatch")
        w = Parser().parsestr(archive.read(wheel_meta_path).decode("utf-8"))
        tags = w.get_all("Tag", [])
        py = f"cp{sys.version_info.major}{sys.version_info.minor}"
        if not tags or not all(tag.startswith(py + "-" + py + "-") for tag in tags):
            raise RuntimeError("wrong CPython ABI tags")
        if sys.platform == "linux":
            if not any(re.search(r"manylinux(?:_2_[0-9]+|2014)", tag) and tag.endswith("_x86_64") for tag in tags):
                raise RuntimeError("Linux wheel must have a verified manylinux x86_64 tag")
            if any(tag.endswith("linux_x86_64") and "manylinux" not in tag for tag in tags):
                raise RuntimeError("raw linux_x86_64 tag not allowed")
        elif sys.platform == "win32":
            if not all(tag.endswith("-win_amd64") for tag in tags):
                raise RuntimeError("Windows wheel must target win_amd64")
        else:
            raise RuntimeError("unsupported staging OS")
        if w.get("Root-Is-Purelib", "").lower() != "false":
            raise RuntimeError("native package incorrectly marked pure")
        rows = list(csv.reader(io.StringIO(
            archive.read(record_path).decode("utf-8")
        )))
        recorded = set()
        for row in rows:
            if len(row) != 3 or row[0] in recorded:
                raise RuntimeError("invalid RECORD row")
            name, digest, bytecount = row
            recorded.add(name)
            if name == record_path:
                if digest or bytecount:
                    raise RuntimeError("RECORD self hash must be empty")
                continue
            if name not in filenames:
                raise RuntimeError("RECORD references missing member")
            data = archive.read(name)
            actual = base64.urlsafe_b64encode(
                hashlib.sha256(data).digest()
            ).rstrip(b"=").decode("ascii")
            if digest != "sha256=" + actual or bytecount != str(len(data)):
                raise RuntimeError("RECORD hash/length mismatch: " + name)
        if recorded != set(filenames):
            raise RuntimeError("RECORD does not cover every wheel member")
        return {
            "schema": "pypcc-observer-final-candidate-wheel/v1",
            "release_approved": False,
            "status": "unpublished_final_candidate",
            "distribution": DIST_NAME,
            "version": DIST_VERSION,
            "compatible_core": CORE_VERSION,
            "candidate_source_commit": source_commit,
            "reviewed_pr_head_sha": candidate_head_sha,
            "source_blob": ORIGINAL_SOURCE_BLOB,
            "wheel_filename": wheel.name,
            "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            "extension_file": modules[0],
            "extension_sha256": hashlib.sha256(archive.read(modules[0])).hexdigest(),
            "wheel_tags": tags,
            "limitations": [
                "Staging only, not a release",
                "RECORD and SHA256 establish integrity only, not trusted provenance",
                "Core and observer 1.5.0 are unreleased candidates pending approval",
                "Only tested ABI/platform combinations may be claimed",
            ],
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wheel", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--core-version-file", required=True)
    p.add_argument("--source-commit", required=True)
    p.add_argument("--candidate-head-sha", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    m = check_wheel(args.wheel, args.source, args.core_version_file, args.source_commit, args.candidate_head_sha)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(
        json.dumps(m, sort_keys=True, indent=2) + "\n", encoding="utf-8",
    )
    (output / "SHA256SUMS").write_text(
        m["wheel_sha256"] + "  " + m["wheel_filename"] + "\n",
        encoding="ascii",
    )
    print("UNIFIED_WHEEL_AUDIT_PASS " + json.dumps(m, sort_keys=True))


if __name__ == "__main__":
    main()
