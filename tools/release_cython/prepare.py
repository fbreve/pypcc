"""Stage ONLY a release-candidate Cython observer, from the pinned core source.

The original native source and production package are never modified.
This preparatory script writes temporary build inputs exclusively under
tools/release_cython and .cache/, and refuses an unaudited core version.
"""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tools.build_live_cython import (  # noqa: E402
    ORIGINAL, EXPECTED_GIT_BLOB, generate, source_blob_sha,
)

REVIEWED_CORE = "1.5.0"
CANDIDATE_SUFFIX = ""
MODULE = "pcc_step_live_research"


def prepare():
    current_version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if current_version != REVIEWED_CORE:
        raise RuntimeError(
            f"unreviewed PCC release version {current_version!r}; "
            f"RC1 builder only supports {REVIEWED_CORE!r}"
        )
    raw = ORIGINAL.read_bytes().replace(b"\r\n", b"\n")
    if b"\r" in raw or source_blob_sha(raw) != EXPECTED_GIT_BLOB:
        raise RuntimeError("release-candidate native source does not match audited Git blob")

    # A separate binary distribution must carry the project MIT license.
    original_license = ROOT / "LICENSE"
    if not original_license.is_file():
        raise RuntimeError("missing project MIT license for optional wheel")
    license_copy = BUILD_DIR / "LICENSE"
    shutil.copyfile(original_license, license_copy)
    if license_copy.read_bytes() != original_license.read_bytes():
        raise RuntimeError("optional wheel license differs from reviewed project license")

    generated = generate()  # Existing fail-closed, hotloop-preserving transform.
    output = BUILD_DIR / f"{MODULE}.pyx"
    shutil.copyfile(generated, output)
    (BUILD_DIR / "_core_version.txt").write_text(current_version + "\n", encoding="utf-8")
    (BUILD_DIR / "_build_version.txt").write_text(
        current_version + CANDIDATE_SUFFIX + "\n", encoding="utf-8"
    )
    print("SOURCE_STAGE_PASS")
    print("CORE_VERSION", current_version)
    print("WHEEL_VERSION", current_version + CANDIDATE_SUFFIX)
    print("SOURCE_GIT_BLOB", EXPECTED_GIT_BLOB)
    return output


if __name__ == "__main__":
    prepare()
