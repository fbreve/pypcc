"""Read-only fail-closed preflight for a *future* PyPCC v1.5.0 candidate.

This script intentionally DOES NOT approve a release, compile extensions, perform
PCC fits, mutate Git, or upload files. Run it from a source tree containing BOTH
the public API (#308) and optional wheel builder (#305). Exit 1 until all pins
have been independently reviewed for the final release.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FINAL_VERSION = "1.5.0"
OPTIONAL_DISTRIBUTION = "pypcc-live-cython"
CURRENT_REVIEWED_NATIVE_BLOB = "021c9a2c34f912e0d8382f05d0e21b9713ffd5fc"


def git_blob_sha(data: bytes) -> str:
    canonical = data.replace(b"\r\n", b"\n")
    if b"\r" in canonical:
        raise ValueError("noncanonical line endings")
    return hashlib.sha1(
        b"blob " + str(len(canonical)).encode("ascii") + b"\0" + canonical
    ).hexdigest()


def main() -> int:
    findings = []
    def check(name: str, condition: bool, details: str) -> None:
        findings.append({"gate": name, "status": "PASS" if condition else "STOP", "details": details})

    version_file = ROOT / "VERSION"
    version = version_file.read_text(encoding="utf-8").strip() if version_file.exists() else None
    check("core-version", version == FINAL_VERSION, f"VERSION={version!r}; target={FINAL_VERSION!r}")

    native = ROOT / "pcc_step.pyx"
    source_blob = git_blob_sha(native.read_bytes()) if native.exists() else None
    check("native-source", source_blob is not None, f"Native Git blob: {source_blob!r}. Must be reviewed at final release freeze.")

    generator = ROOT / "tools/build_live_cython.py"
    generator_text = generator.read_text(encoding="utf-8") if generator.exists() else ""
    check("native-generator-present", generator.exists(), "Must carry the exact reviewed #305 generator in the integrated source tree.")
    check("native-pin-matches", bool(source_blob) and
          f'EXPECTED_GIT_BLOB = "{source_blob}"' in generator_text,
          "Generator must pin the exact frozen native source blob (not automatically rewritten).")

    release_dir = ROOT / "tools/release_cython"
    prep = (release_dir / "prepare.py")
    setup = (release_dir / "setup.py")
    audit = ROOT / "release_tools/unified_wheel_audit.py"
    compat = ROOT / "pcc_observation_support/cython_compat.py"
    for name, path in (("wheel-prepare", prep), ("wheel-setup", setup),
                       ("wheel-auditor", audit), ("runtime-compatibility", compat)):
        content = path.read_text(encoding="utf-8") if path.exists() else ""
        check(name + "-present", bool(content), str(path.relative_to(ROOT)))
        check(name + "-no-staging-version",
              bool(content) and "1.4.0.dev1" not in content and "0.0.0.dev0" not in content,
              "Historical staging versions must not be accepted by the final release implementation.")

    check("distribution-name", compat.exists() and
          OPTIONAL_DISTRIBUTION in compat.read_text(encoding="utf-8"),
          "Final optional package name must remain pypcc-live-cython.")

    # Must be separately attested by the reviewed final CI and artifact provenance.
    # These cannot safely be inferred from files present in a pull-request tree.
    check("final-binary-abi-matrix", False,
          "Needs final built wheels and installed parity for explicitly supported OS/Python/NumPy ABIs.")
    check("final-artifact-provenance", False,
          "Needs final wheel SHA-256 manifest, immutable source SHA and release review.")
    check("maintainer-release-authorization", False,
          "No release or merge authorization has been granted.")

    report = {"schema": "pypcc-v1.5.0-freeze-preflight/v1",
              "target": FINAL_VERSION, "release_approved": False,
              "overall": "STOP", "findings": findings}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1


if __name__ == "__main__":
    sys.exit(main())
