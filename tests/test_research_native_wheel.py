"""No build, no fit: inspect optional Cython wheel policy and blob pin."""
import tempfile
import unittest
import zipfile
from pathlib import Path
from experiments.build_live_cython_wheel import inspect_wheel


class ResearchWheelManifestTests(unittest.TestCase):
    def _wheel(self, members):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "research.whl"
        with zipfile.ZipFile(path, "w") as out:
            for member in members:
                out.writestr(member, b"")
        return path

    def test_reject_any_production_backend_binary(self):
        with self.assertRaises(RuntimeError):
            inspect_wheel(self._wheel([
                "pcc_step.cp312-win_amd64.pyd",
                "pypcc_live_cython_research-0.0.0.dist-info/WHEEL",
                "pypcc_live_cython_research-0.0.0.dist-info/RECORD",
            ]))

    def test_reject_embedded_production_files(self):
        from importlib.machinery import EXTENSION_SUFFIXES
        suffix = EXTENSION_SUFFIXES[0]
        for bad in ("pcc.py", "pcc_step.pyx", "experiments/evil.py"):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                inspect_wheel(self._wheel([
                    "pcc_step_live_research" + suffix,
                    bad,
                    "pypcc_live_cython_research-0.0.0.dist-info/WHEEL",
                    "pypcc_live_cython_research-0.0.0.dist-info/RECORD",
                ]))

    def test_accept_exactly_one_research_extension(self):
        from importlib.machinery import EXTENSION_SUFFIXES
        name = "pcc_step_live_research" + EXTENSION_SUFFIXES[0]
        wheel = self._wheel([
            name, "pypcc_live_cython_research-0.0.0.dist-info/WHEEL",
            "pypcc_live_cython_research-0.0.0.dist-info/RECORD",
        ])
        self.assertEqual(inspect_wheel(wheel), name)


if __name__ == "__main__":
    unittest.main()
