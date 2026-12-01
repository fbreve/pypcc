"""Synthetic ZIP fixtures for release-pair audit. No PCC propagations or fits."""
import base64
import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from release_tools.audit_release_pair import audit_wheel

LICENSE = b"MIT License\n\nCopyright (c) 2026 Fabricio Aparecido Breve\n"
TAG = "cp310-cp310-manylinux_2_17_x86_64"


def fake_wheel(directory: Path, distribution: str, *,
               version: str = "1.5.0",
               license_bytes: bytes = LICENSE,
               corrupt_record: bool = False,
               include_extension: bool = True,
               platform_tag: str = "manylinux_2_17_x86_64") -> Path:
    native = ("pcc_step." if distribution == "pcc_step" else
              "pcc_step_live_research.") + "cpython-310-x86_64-linux-gnu.so"
    wheel_path = directory / (
        f"{distribution}-{version}-cp310-cp310-{platform_tag}.whl"
    )
    prefix = f"{distribution}-{version}.dist-info/"
    name = "pcc_step" if distribution == "pcc_step" else "pypcc-live-cython"
    members = {
        prefix + "METADATA": (
            f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n"
        ).encode(),
        prefix + "WHEEL": (
            "Wheel-Version: 1.0\nRoot-Is-Purelib: false\n"
            f"Tag: cp310-cp310-{platform_tag}\n"
        ).encode(),
        prefix + "licenses/LICENSE": license_bytes,
    }
    if include_extension:
        members[native] = b"synthetic test native bytes, not executable"
    if distribution == "pcc_step":
        members["pcc.py"] = b"# minimal fake module\n"
    entries = []
    for path, data in members.items():
        value = hashlib.sha256(data).digest()
        digest = base64.urlsafe_b64encode(value).rstrip(b"=").decode()
        entries.append(f"{path},sha256={digest},{len(data)}\n")
    entries.append(f"{prefix}RECORD,,\n")
    members[prefix + "RECORD"] = "".join(entries).encode()
    if corrupt_record:
        members["pcc.py"] = b"data modified after RECORD was signed"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        for name, contents in members.items():
            archive.writestr(name, contents)
    return wheel_path


class ReleasePairAuditTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_valid_two_wheels(self):
        for distribution in ("pcc_step", "pypcc_live_cython"):
            path = fake_wheel(self.root, distribution)
            record = audit_wheel(path, distribution, "cp310", "linux", LICENSE)
            self.assertEqual(record["version"], "1.5.0")
            self.assertTrue(record["license_verified"])
            self.assertEqual(len(record["sha256"]), 64)

    def test_missing_extension_rejected(self):
        path = fake_wheel(self.root, "pypcc_live_cython", include_extension=False)
        with self.assertRaisesRegex(RuntimeError, "native extension"):
            audit_wheel(path, "pypcc_live_cython", "cp310", "linux", LICENSE)

    def test_wrong_license_rejected_even_with_valid_record(self):
        path = fake_wheel(self.root, "pypcc_live_cython", license_bytes=b"Bad License")
        with self.assertRaisesRegex(RuntimeError, "LICENSE"):
            audit_wheel(path, "pypcc_live_cython", "cp310", "linux", LICENSE)

    def test_corrupted_record_rejected(self):
        path = fake_wheel(self.root, "pcc_step", corrupt_record=True)
        with self.assertRaisesRegex(RuntimeError, "RECORD checksum"):
            audit_wheel(path, "pcc_step", "cp310", "linux", LICENSE)

    def test_wrong_version_rejected(self):
        path = fake_wheel(self.root, "pcc_step", version="1.4.0")
        with self.assertRaisesRegex(RuntimeError, "name/version/ABI"):
            audit_wheel(path, "pcc_step", "cp310", "linux", LICENSE)

    def test_wrong_python_abi_rejected(self):
        path = fake_wheel(self.root, "pcc_step")
        with self.assertRaisesRegex(RuntimeError, "name/version/ABI"):
            audit_wheel(path, "pcc_step", "cp312", "linux", LICENSE)

    def test_nonportable_linux_tag_rejected(self):
        path = fake_wheel(self.root, "pcc_step", platform_tag="linux_x86_64")
        with self.assertRaisesRegex(RuntimeError, "non-manylinux"):
            audit_wheel(path, "pcc_step", "cp310", "linux", LICENSE)

    def test_wrong_windows_arch_rejected(self):
        path = fake_wheel(self.root, "pcc_step", platform_tag="win32")
        with self.assertRaisesRegex(RuntimeError, "Windows architecture"):
            audit_wheel(path, "pcc_step", "cp310", "windows", LICENSE)


if __name__ == "__main__":
    unittest.main()
