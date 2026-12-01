"""Build an OPTIONAL isolated research-only Cython observer wheel.

No production setup.py, pcc_step.pyx, VERSION or installed PCC distribution
changes. This binary wheel contains only pcc_step_live_research, generated
through the original pinned-source fail-closed splice. Not an official package.
"""
from pathlib import Path
import os
import sys
import zipfile
from importlib.machinery import EXTENSION_SUFFIXES

from experiments.build_live_cython import (
    ROOT, MODULE, EXPECTED_GIT_BLOB, generate, source_blob_sha, ORIGINAL,
)

DISTRIBUTION = "pypcc-live-cython-research"


def inspect_wheel(wheel):
    """Check archive membership; absence of production backend is mandatory."""
    wheel = Path(wheel)
    with zipfile.ZipFile(wheel) as archive:
        paths = archive.namelist()
        binaries = [
            path for path in paths
            if any(path.endswith(suffix) for suffix in EXTENSION_SUFFIXES)
        ]
        if len(binaries) != 1:
            raise RuntimeError("wheel must contain exactly one native extension")
        if not binaries[0].startswith(MODULE + "."):
            raise RuntimeError("wheel does not contain research-only extension")
        if any(
            item.startswith("pcc_step.") or
            item.startswith("pcc.py") or
            item.endswith((".pyx", ".c", ".cpp")) or
            item.startswith("experiments/")
            for item in paths
        ):
            raise RuntimeError("wheel unexpectedly includes production/source files")
        if not any(name.endswith(".dist-info/WHEEL") for name in paths):
            raise RuntimeError("wheel metadata missing")
        if not any(name.endswith(".dist-info/RECORD") for name in paths):
            raise RuntimeError("wheel record missing")
    return binaries[0]


def build_wheel():
    from setuptools import Extension, setup
    from Cython.Build import cythonize
    import numpy as np

    # git-blob safety check is performed before source generation or build.
    raw = ORIGINAL.read_bytes().replace(b"\r\n", b"\n")
    if b"\r" in raw or source_blob_sha(raw) != EXPECTED_GIT_BLOB:
        raise RuntimeError("production native source drift; cannot build wheel")
    pyx = generate()
    scratch = ROOT / ".cache" / "research_live_cython_wheel"
    dist = scratch / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    flags = ["/O2"] if os.name == "nt" else ["-O3"]
    extension = Extension(
        MODULE, [str(pyx)], include_dirs=[np.get_include()],
        extra_compile_args=flags,
    )
    setup(
        name=DISTRIBUTION,
        version="0.0.0.dev0",
        description="OPTIONAL pinned research-only PCC native observer",
        python_requires=">=3.10",
        install_requires=["numpy>=2,<3"],
        packages=[],
        py_modules=[],
        ext_modules=cythonize([extension], language_level="3", force=True),
        zip_safe=False,
        script_args=[
            "build", "--build-base", str(scratch / "build"),
            "bdist_wheel", "--dist-dir", str(dist),
        ],
    )
    wheels = sorted(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(
            "expected one wheel; clean the research dist directory if stale"
        )
    binary = inspect_wheel(wheels[0])
    print(f"RESEARCH_WHEEL_PASS {wheels[0]}")
    print(f"NATIVE_MEMBER {binary}")
    print(f"SOURCE_GIT_BLOB {EXPECTED_GIT_BLOB}")
    return wheels[0]


def main():
    if len(sys.argv) != 1:
        raise SystemExit("usage: python -m experiments.build_live_cython_wheel")
    build_wheel()


if __name__ == "__main__":
    main()
