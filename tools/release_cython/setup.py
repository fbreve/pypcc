"""Build-only native observer wheel. Invoke only after prepare.py in CI.

No file in the production PyPCC distribution is changed or installed by
building this package. The 1.5.0 build remains UNPUBLISHED until independently approved.
"""
from pathlib import Path
from setuptools import Extension, setup
from Cython.Build import cythonize
import numpy as np
import os

HERE = Path(__file__).resolve().parent
MODULE = "pcc_step_live_research"
pyx = HERE / (MODULE + ".pyx")
core = HERE / "_core_version.txt"
candidate = HERE / "_build_version.txt"
if not pyx.is_file() or not core.is_file() or not candidate.is_file():
    raise RuntimeError("missing staged source/version; run prepare.py first")
core_version = core.read_text(encoding="utf-8").strip()
candidate_version = candidate.read_text(encoding="utf-8").strip()
if core_version != "1.5.0" or candidate_version != core_version:
    raise RuntimeError("unsupported release candidate version; re-audit first")

flags = ["/O2"] if os.name == "nt" else ["-O3"]
extensions = [Extension(
    MODULE, [MODULE + ".pyx"], include_dirs=[np.get_include()],
    extra_compile_args=flags,
)]
setup(
    name="pypcc-live-cython",
    version=candidate_version,
    description="Optional Cython PCC propagation observer (UNPUBLISHED RELEASE CANDIDATE)",
    python_requires=">=3.10",
    license="MIT",
    license_files=["LICENSE"],
    packages=[],
    py_modules=[],
    install_requires=["numpy>=2,<3"],
    ext_modules=cythonize(extensions, language_level="3", force=True),
    zip_safe=False,
)
