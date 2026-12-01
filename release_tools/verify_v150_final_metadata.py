"""Read-only, no-fit static contract for the UNPUBLISHED 1.5.0 final-version wheel pair.

This static check is not a binary ABI test, provenance signature, or approval to
publish a release. The separate v1.5.0 final-release preflight remains STOP.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.build_live_cython import EXPECTED_GIT_BLOB, ORIGINAL  # noqa: E402
from tools.release_cython.prepare import REVIEWED_CORE, CANDIDATE_SUFFIX  # noqa: E402
from tools.release_cython.audit import (  # noqa: E402
    EXPECTED_CORE as STAGING_CORE,
    EXPECTED_VERSION as STAGING_OBSERVER,
    SOURCE_BLOB as STAGING_SOURCE,
)
from release_tools.unified_wheel_audit import (  # noqa: E402
    CORE_VERSION, DIST_VERSION, ORIGINAL_SOURCE_BLOB, DIST_NAME,
)
from pcc_observation_support.cython_compat import (  # noqa: E402
    SUPPORTED_PROTOTYPE_PAIR, WHEEL_DISTRIBUTION,
)

RC = "1.5.0"
PIN = "021c9a2c34f912e0d8382f05d0e21b9713ffd5fc"


def canonical_blob(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if b"\r" in raw:
        raise RuntimeError("native source has noncanonical newlines")
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def main():
    found = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if found != RC:
        raise RuntimeError(f"core version differs from unpublished FINAL_CANDIDATE: {found!r}")
    if ORIGINAL.resolve() != (ROOT / "pcc_step.pyx").resolve():
        raise RuntimeError("builder uses a different native source path")
    actual = canonical_blob(ORIGINAL)
    if actual != PIN or EXPECTED_GIT_BLOB != PIN or STAGING_SOURCE != PIN or ORIGINAL_SOURCE_BLOB != PIN:
        raise RuntimeError(f"native source and generator/auditor pins disagree: {actual}")
    if not (REVIEWED_CORE == STAGING_CORE == CORE_VERSION == RC and
            CANDIDATE_SUFFIX == "" and
            STAGING_OBSERVER == DIST_VERSION == RC and
            SUPPORTED_PROTOTYPE_PAIR == (RC, RC) and
            WHEEL_DISTRIBUTION == DIST_NAME == "pypcc-live-cython"):
        raise RuntimeError("core/optional wheel version metadata disagree")
    setup = (ROOT / "tools/release_cython/setup.py").read_text(encoding="utf-8")
    if 'core_version != "1.5.0" or candidate_version != core_version' not in setup:
        raise RuntimeError("optional wheel builder admission differs from FINAL_CANDIDATE")
    if "1.4.0.dev1" in setup or "0.0.0.dev0" in setup or "1.5.0rc1" in setup:
        raise RuntimeError("obsolete staging wheel admitted by builder")
    print(f"FINAL_CANDIDATE_SOURCE_METADATA_PASS core={RC} observer={RC} native_git_blob={PIN}")
    print("NOT_RELEASE_APPROVED: no binary compilation, scientific fit or publication")
    return 0


if __name__ == "__main__":
    sys.exit(main())
