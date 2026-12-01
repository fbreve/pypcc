"""Offline, fail-closed manifest for an UNPUBLISHED optional observer wheel.

This script does not upload wheels or create releases. Its output is a
reviewable preflight manifest, not a signature or a reproducible-build proof.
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
import sysconfig
import zipfile

EXPECTED_SOURCE_BLOB = "021c9a2c34f912e0d8382f05d0e21b9713ffd5fc"
OBSERVER_DIST = "pypcc-live-cython-research"
OBSERVER_VERSION = "0.0.0.dev0"
PROTOTYPE_CORE = "1.4.0"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_blob_sha(data):
    data = data.replace(b"\r\n", b"\n")
    return hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    ).hexdigest()


def inspect_wheel(path, source_path, version_path, *, expected_platform_tag=None, require_portable_linux=False):
    """Validate wheel contents, RECORD integrity, tag and source-core pin."""
    path, source_path, version_path = map(
        Path, (path, source_path, version_path)
    )
    if version_path.read_text(encoding="utf-8").strip() != PROTOTYPE_CORE:
        raise RuntimeError("core version changed; prototype audit must STOP")
    if git_blob_sha(source_path.read_bytes()) != EXPECTED_SOURCE_BLOB:
        raise RuntimeError("original Cython source Git blob mismatch")

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or any(
            x.startswith("/") or ".." in Path(x).parts for x in names
        ):
            raise RuntimeError("unsafe or duplicate wheel member")
        infos = [x for x in z.infolist() if not x.is_dir()]
        files = [x.filename for x in infos]
        dist_info = [
            x for x in files if x.endswith(".dist-info/METADATA")
        ]
        if len(dist_info) != 1:
            raise RuntimeError("missing/multiple wheel METADATA")
        prefix = dist_info[0].rsplit("/", 1)[0]
        expected_prefix = "pypcc_live_cython_research-0.0.0.dev0.dist-info"
        if prefix != expected_prefix:
            raise RuntimeError("unexpected wheel dist-info directory")

        def member(filename):
            if filename not in files:
                raise RuntimeError("missing wheel member: " + filename)
            return z.read(filename)

        meta = Parser().parsestr(member(prefix + "/METADATA").decode("utf-8"))
        if (meta.get("Name", "").lower().replace("_", "-") != OBSERVER_DIST
                or meta.get("Version") != OBSERVER_VERSION):
            raise RuntimeError("optional wheel name/version mismatch")

        wheel_data = Parser().parsestr(
            member(prefix + "/WHEEL").decode("utf-8")
        )
        tags = wheel_data.get_all("Tag", [])
        py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        current_platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        if expected_platform_tag is not None:
            if sys.platform != "linux" or expected_platform_tag != "manylinux_2_28_x86_64":
                raise RuntimeError("unsupported explicit manylinux platform policy")
            current_platform = expected_platform_tag
        if not tags or not any(
            tag.startswith(py_tag + "-") and
            tag.endswith("-" + current_platform)
            for tag in tags
        ):
            raise RuntimeError("wheel tag does not match current build interpreter")
        if wheel_data.get("Root-Is-Purelib", "").lower() != "false":
            raise RuntimeError("native observer wheel incorrectly marked pure")

        binaries = [
            x for x in files if x.startswith("pcc_step_live_research.")
            and (x.endswith(".pyd") or x.endswith(".so"))
        ]
        if len(binaries) != 1:
            raise RuntimeError("expected exactly one observer extension")
        if any(not (x == binaries[0] or x.startswith(prefix + "/"))
               for x in files):
            raise RuntimeError("wheel includes extra code outside research extension")

        record_path = prefix + "/RECORD"
        record = list(csv.reader(
            io.StringIO(member(record_path).decode("utf-8"))
        ))
        seen = set()
        for row in record:
            if len(row) != 3 or row[0] in seen:
                raise RuntimeError("malformed/duplicate wheel RECORD")
            name, digest, size = row
            seen.add(name)
            if name == record_path:
                if digest or size:
                    raise RuntimeError("RECORD self entry must not be hashed")
                continue
            data = member(name)
            encoded = base64.urlsafe_b64encode(
                hashlib.sha256(data).digest()
            ).rstrip(b"=").decode("ascii")
            if digest != "sha256=" + encoded or size != str(len(data)):
                raise RuntimeError("wheel RECORD hash/size mismatch: " + name)
        if seen != set(files):
            raise RuntimeError("wheel RECORD missing/extra members")

        is_manylinux = any("manylinux" in tag for tag in tags)
        is_windows = sys.platform == "win32"
        release_portable = is_windows or is_manylinux
        if require_portable_linux and (sys.platform != "linux" or not is_manylinux):
            raise RuntimeError("portable manylinux tag missing; not admissible")
        return {
            "schema": "pypcc-optional-cython-wheel-preflight/v1",
            "status": "research_artifact_only",
            "release_approved": False,
            "distribution": OBSERVER_DIST,
            "wheel_version": OBSERVER_VERSION,
            "compatible_core_version": PROTOTYPE_CORE,
            "source_git_blob": EXPECTED_SOURCE_BLOB,
            "wheel_file": path.name,
            "wheel_sha256": sha256(path.read_bytes()),
            "extension_file": binaries[0],
            "extension_sha256": sha256(member(binaries[0])),
            "wheel_tags": tags,
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "portable_linux_tag_present": is_manylinux,
            "platform_release_portability_gate": release_portable,
            "limitations": [
                "Unsigned, unpublished research prototype",
                "Git source/blob + RECORD are integrity checks, not supply-chain attestation",
                "Not certified as reproducible",
                "Manylinux validation not done unless separately built/audited",
                "Version pair is a temporary 1.4.0/0.0.0.dev0 prototype",
            ],
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wheel", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--core-version-file", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--expected-platform-tag", default=None)
    p.add_argument("--require-portable-linux", action="store_true")
    args = p.parse_args()
    report = inspect_wheel(
        args.wheel, args.source, args.core_version_file,
        expected_platform_tag=args.expected_platform_tag,
        require_portable_linux=args.require_portable_linux,
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "SHA256SUMS").write_text(
        report["wheel_sha256"] + "  " + report["wheel_file"] + "\n",
        encoding="ascii",
    )
    print("OBSERVER_PREFLIGHT_PASS " + json.dumps(report, sort_keys=True))
    if not report["platform_release_portability_gate"]:
        print("WARNING: Linux wheel lacks manylinux portable tag; NOT releasable")


if __name__ == "__main__":
    main()
