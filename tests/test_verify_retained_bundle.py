"""Synthetic, no-fit checks of the all-or-nothing 9-file retention gate."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from release_tools import verify_retained_bundle as audit

COMMIT = "a" * 40


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def mock_sdist(path, root):
    return {
        "filename": path.name,
        "sha256": sha256(path.read_bytes()),
        "version": "1.5.0",
        "release_approved": False,
    }


def mock_pair(source, commit, core, observer, abi, platform):
    def artifact(path):
        return {"sha256": sha256(path.read_bytes()), "filename": path.name}
    return {
        "source_commit": commit,
        "python_abi": abi,
        "platform": platform,
        "artifacts": [artifact(core), artifact(observer)],
        "release_approved": False,
    }


class CompleteBundleTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name)
        self.source = self.path / "checked-out-source"
        self.source.mkdir()
        self.parts = self.path / "staged"
        self.parts.mkdir()
        p1 = patch.object(audit.subprocess, "check_output", return_value=COMMIT + "\n")
        p2 = patch.object(audit, "audit_sdist", side_effect=mock_sdist)
        p3 = patch.object(audit, "build_manifest", side_effect=mock_pair)
        for p in (p1, p2, p3):
            p.start()
            self.addCleanup(p.stop)
        self.make_all_parts()

    def make_all_parts(self):
        sdist_dir = self.parts / f"unpublished-v1.5.0-part-sdist-{COMMIT}"
        (sdist_dir / "sdist-stage").mkdir(parents=True)
        (sdist_dir / "sdist-audit").mkdir()
        source = sdist_dir / "sdist-stage/pcc_step-1.5.0.tar.gz"
        source.write_bytes(b"synthetic source tarball fixture, not a real tar")
        manifest = mock_sdist(source, self.source)
        manifest["source_commit"] = COMMIT
        (sdist_dir / "sdist-audit/sdist-manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        (sdist_dir / "sdist-audit/sdist-SHA256SUMS.txt").write_text(
            f"{manifest['sha256']}  {source.name}\n", encoding="ascii"
        )

        for platform, abi in audit.MATRIX:
            part = (self.parts /
                    f"unpublished-v1.5.0-part-{platform}-{abi}-{COMMIT}")
            for folder in ("core-wheels", "observer-wheels", "release-audit"):
                (part / folder).mkdir(parents=True)
            core = part / "core-wheels" / f"pcc_step-1.5.0-{abi}-{abi}-{platform}.whl"
            obs = part / "observer-wheels" / f"pypcc_live_cython-1.5.0-{abi}-{abi}-{platform}.whl"
            core.write_bytes(f"synthetic core {platform} {abi}".encode())
            obs.write_bytes(f"synthetic observer {platform} {abi}".encode())
            pair = mock_pair(self.source, COMMIT, core, obs, abi, platform)
            (part / "release-audit/manifest.json").write_text(
                json.dumps(pair), encoding="utf-8"
            )
            checksum = "".join(
                f"{a['sha256']}  {a['filename']}\n" for a in pair["artifacts"]
            )
            (part / "release-audit/SHA256SUMS.txt").write_text(
                checksum, encoding="ascii"
            )

    def test_valid_exact_nine_archives(self):
        report = audit.verify_staged_bundle(self.parts, self.source, COMMIT)
        self.assertEqual(report["file_count"], 9)
        self.assertEqual(len(report["wheel_pairs"]), 4)
        self.assertFalse(report["release_approved"])
        self.assertEqual(len(report["sha256sums"].splitlines()), 9)
        for line in report["sha256sums"].splitlines():
            digest, name = line.split("  ", 1)
            self.assertEqual(sha256((self.path / name).read_bytes()), digest)

    def test_extra_nested_file_rejected(self):
        part = self.parts / f"unpublished-v1.5.0-part-linux-cp310-{COMMIT}"
        (part / "release-audit/unexpected.txt").write_text("extra", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "unexpected staged file inventory"):
            audit.verify_staged_bundle(self.parts, self.source, COMMIT)

    def test_extra_top_level_file_rejected(self):
        (self.parts / "unexpected.txt").write_text("extra", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "non-directory staging entry"):
            audit.verify_staged_bundle(self.parts, self.source, COMMIT)

    def test_missing_platform_pair_rejected(self):
        part = self.parts / f"unpublished-v1.5.0-part-linux-cp310-{COMMIT}"
        import shutil
        shutil.rmtree(part)
        with self.assertRaisesRegex(RuntimeError, "incomplete or unexpected"):
            audit.verify_staged_bundle(self.parts, self.source, COMMIT)

    def test_extra_unreviewed_part_rejected(self):
        (self.parts / "unexpected-extra").mkdir()
        with self.assertRaisesRegex(RuntimeError, "incomplete or unexpected"):
            audit.verify_staged_bundle(self.parts, self.source, COMMIT)

    def test_modified_observer_binary_rejected(self):
        part = self.parts / f"unpublished-v1.5.0-part-windows-cp312-{COMMIT}"
        wheel = next((part / "observer-wheels").glob("*.whl"))
        wheel.write_bytes(b"MODIFIED AFTER AUDIT")
        with self.assertRaisesRegex(RuntimeError, "binary manifest mismatch"):
            audit.verify_staged_bundle(self.parts, self.source, COMMIT)

    def test_missing_core_binary_rejected(self):
        part = self.parts / f"unpublished-v1.5.0-part-linux-cp312-{COMMIT}"
        next((part / "core-wheels").glob("*.whl")).unlink()
        with self.assertRaisesRegex(RuntimeError, "incomplete binary wheel pair"):
            audit.verify_staged_bundle(self.parts, self.source, COMMIT)

    def test_modified_source_tarball_rejected(self):
        part = self.parts / f"unpublished-v1.5.0-part-sdist-{COMMIT}"
        tar = part / "sdist-stage/pcc_step-1.5.0.tar.gz"
        tar.write_bytes(b"MODIFIED AFTER AUDIT")
        with self.assertRaisesRegex(RuntimeError, "tarball differs"):
            audit.verify_staged_bundle(self.parts, self.source, COMMIT)

    def test_modified_checksum_file_rejected(self):
        part = self.parts / f"unpublished-v1.5.0-part-linux-cp310-{COMMIT}"
        (part / "release-audit/SHA256SUMS.txt").write_text(
            "wrong fingerprint\n", encoding="ascii"
        )
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            audit.verify_staged_bundle(self.parts, self.source, COMMIT)

    def test_wrong_checkout_sha_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "pinned commit"):
            audit.verify_staged_bundle(self.parts, self.source, "b" * 40)


if __name__ == "__main__":
    unittest.main()
