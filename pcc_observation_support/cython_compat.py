"""Fail-closed compatibility admission for the optional Cython observer wheel.

This PRE-RELEASE policy accepts the single pinned staged wheel candidate
from PR #305 and exactly the original 1.4.0 core. The old dev0 research
wheel is intentionally not accepted. Neither variant is a public release. It is not a cryptographic provenance/ABI attestation. A public
release must replace the prototype wheel with a versioned, audited binary
distribution and define a compatibility matrix for the released core.
"""
from importlib import metadata
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

CORE_DISTRIBUTION = "pcc_step"
WHEEL_DISTRIBUTION = "pypcc-live-cython"
SUPPORTED_PROTOTYPE_PAIR = ("1.4.0", "1.4.0.dev1")


def require_compatible_cython_wheel(native_module):
    """Validate before any Cython observation, fit mutation, or RNG draw."""
    try:
        core_version = metadata.version(CORE_DISTRIBUTION)
        observer_version = metadata.version(WHEEL_DISTRIBUTION)
        observer_dist = metadata.distribution(WHEEL_DISTRIBUTION)
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "Cython observation requires the separately installed, "
            "audited optional staging wheel"
        ) from error

    if (core_version, observer_version) != SUPPORTED_PROTOTYPE_PAIR:
        raise RuntimeError(
            "unsupported optional Cython observation version pair: "
            f"core={core_version!r}, observer={observer_version!r}; "
            f"prototype expects {SUPPORTED_PROTOTYPE_PAIR!r}"
        )

    # A manually compiled extension on PYTHONPATH is not a wheel, even when
    # a matching distribution is present. Require that the imported module
    # resolves to exactly the native file listed by the wheel RECORD.
    module_path = Path(getattr(native_module, "__file__", "")).resolve()
    wheel_files = observer_dist.files
    if not wheel_files:
        raise RuntimeError("optional Cython wheel has no installed file record")

    matches = [
        Path(observer_dist.locate_file(item)).resolve()
        for item in wheel_files
        if Path(str(item)).name.startswith("pcc_step_live_research.")
        and str(item).endswith(tuple(EXTENSION_SUFFIXES))
    ]
    if len(matches) != 1 or matches[0] != module_path:
        raise RuntimeError(
            "loaded Cython observer is not the extension owned by "
            "the expected installed optional wheel"
        )
    return (core_version, observer_version)
