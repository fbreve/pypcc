"""Pure-stdlib synthetic sdist archive audit tests; no PCC fits."""
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from release_tools import audit_sdist_v150 as audit

NATIVE = b"# synthetic frozen native Cython source\n"


def make_fixture(root: Path, *, missing=None, modified=None,
                 pkg_version="1.5.0", extra=None) -> Path:
    """Create checked-out synthetic sources and an archive with optional defects."""
    source = root / "source"
    source.mkdir()
    for relative in audit.REQUIRED_SOURCE:
        contents = NATIVE if relative == "pcc_step.pyx" else (relative + "\n").encode()
        if relative == "VERSION":
            contents = b"1.5.0\n"
        elif relative == "LICENSE":
            contents = b"MIT License\n\nSynthetic fixture\n"
        out = source / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(contents)

    archive_path = root / "pcc_step-1.5.0.tar.gz"
    with tarfile.open(archive_path, "w:gz") as output:
        root_entry = tarfile.TarInfo(audit.PREFIX)
        root_entry.type = tarfile.DIRTYPE
        output.addfile(root_entry)
        members = {relative: (source / relative).read_bytes()
                   for relative in audit.REQUIRED_SOURCE}
        members["PKG-INFO"] = (
            f"Metadata-Version: 2.4\nName: pcc_step\nVersion: {pkg_version}\n"
        ).encode()
        if missing:
            members.pop(missing)
        if modified:
            members[modified] += b"CHANGED"
        if extra:
            members.update(extra)
        for relative, contents in members.items():
            member = tarfile.TarInfo(f"{audit.PREFIX}/{relative}")
            member.size = len(contents)
            output.addfile(member, io.BytesIO(contents))
    return archive_path, source


class SourceArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pin = patch.object(audit, "NATIVE_BLOB", audit.git_blob(NATIVE))
        self.pin.start()
        self.addCleanup(self.pin.stop)

    def test_valid_original_archive(self):
        a, checkout = make_fixture(self.root)
        manifest = audit.audit_sdist(a, checkout)
        self.assertEqual(manifest["version"], "1.5.0")
        self.assertFalse(manifest["release_approved"])
        self.assertIn("LICENSE", manifest["source_members_verified"])
        self.assertEqual(len(manifest["sha256"]), 64)

    def test_missing_native_source_rejected(self):
        a, checkout = make_fixture(self.root, missing="pcc_step.pyx")
        with self.assertRaisesRegex(RuntimeError, "missing required"):
            audit.audit_sdist(a, checkout)

    def test_missing_license_rejected(self):
        a, checkout = make_fixture(self.root, missing="LICENSE")
        with self.assertRaisesRegex(RuntimeError, "missing required"):
            audit.audit_sdist(a, checkout)

    def test_changed_tracked_source_rejected(self):
        a, checkout = make_fixture(self.root, modified="pcc_observation.py")
        with self.assertRaisesRegex(RuntimeError, "differs from checkout"):
            audit.audit_sdist(a, checkout)

    def test_wrong_metadata_version_rejected(self):
        a, checkout = make_fixture(self.root, pkg_version="1.4.0")
        with self.assertRaisesRegex(RuntimeError, "invalid PKG-INFO"):
            audit.audit_sdist(a, checkout)

    def test_unexpected_extra_archive_filename_rejected(self):
        a, checkout = make_fixture(self.root)
        wrong_name = self.root / "pcc_step-9.0.0.tar.gz"
        a.rename(wrong_name)
        with self.assertRaisesRegex(RuntimeError, "unexpected sdist filename"):
            audit.audit_sdist(wrong_name, checkout)

    def test_traversal_member_rejected(self):
        a, checkout = make_fixture(self.root, extra={"../outside.txt": b"bad"})
        with self.assertRaisesRegex(RuntimeError, "unsafe"):
            audit.audit_sdist(a, checkout)

    def test_symlink_member_rejected(self):
        a, checkout = make_fixture(self.root)
        with tarfile.open(a, "r:gz") as src:
            members = [(m, src.extractfile(m).read() if m.isfile() else None)
                       for m in src.getmembers()]
        with tarfile.open(a, "w:gz") as dst:
            for m, data in members:
                dst.addfile(m, io.BytesIO(data) if data is not None else None)
            bad = tarfile.TarInfo(f"{audit.PREFIX}/linked")
            bad.type = tarfile.SYMTYPE
            bad.linkname = "../LICENSE"
            dst.addfile(bad)
        with self.assertRaisesRegex(RuntimeError, "links and special"):
            audit.audit_sdist(a, checkout)

    def test_duplicate_member_rejected(self):
        a, checkout = make_fixture(self.root)
        with tarfile.open(a, "r:gz") as src:
            members = [(m, src.extractfile(m).read() if m.isfile() else None)
                       for m in src.getmembers()]
        with tarfile.open(a, "w:gz") as dst:
            for m, data in members:
                dst.addfile(m, io.BytesIO(data) if data is not None else None)
            extra = tarfile.TarInfo(f"{audit.PREFIX}/LICENSE")
            extra.size = 5
            dst.addfile(extra, io.BytesIO(b"again"))
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            audit.audit_sdist(a, checkout)

    def test_wrong_checkout_version_rejected(self):
        a, checkout = make_fixture(self.root)
        (checkout / "VERSION").write_text("1.4.0\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "VERSION mismatch"):
            audit.audit_sdist(a, checkout)

    def test_native_pin_rejected(self):
        a, checkout = make_fixture(self.root)
        (checkout / "pcc_step.pyx").write_bytes(b"tampered source")
        with self.assertRaisesRegex(RuntimeError, "native source"):
            audit.audit_sdist(a, checkout)

    def test_extra_build_cache_rejected(self):
        a, checkout = make_fixture(self.root, extra={".cache/data.txt": b"private"})
        with self.assertRaisesRegex(RuntimeError, "internal build"):
            audit.audit_sdist(a, checkout)


if __name__ == "__main__":
    unittest.main()
