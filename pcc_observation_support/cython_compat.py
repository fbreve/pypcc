"""Fail-closed admission for the unpublished, installed RC1 observer wheel.

This permits ONLY the paired 1.5.0rc1 distributions validated from a single
frozen candidate tree; it does not authorize stable release or publication.
The historical research and staging wheels are rejected. Matching installed
metadata and RECORD path are not cryptographic provenance/ABI attestation.
A separately reviewed, exact 1.5.0 pair is required for the final release.
"""
from importlib import metadata
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

CORE_DISTRIBUTION = "pcc_step"
WHEEL_DISTRIBUTION = "pypcc-live-cython"
SUPPORTED_PROTOTYPE_PAIR = ("1.5.0rc1", "1.5.0rc1")


def require_compatible_cython_wheel(native_module):
    """Validate before any Cython observation, fit mutation, or RNG draw."""
    try:
        core_version = metadata.version(CORE_DISTRIBUTION)
        observer_version = metadata.version(WHEEL_DISTRIBUTION)
        observer_dist = metadata.distribution(WHEEL_DISTRIBUTION)
    except metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "Cython observation requires the separately installed, "
            "audited, unpublished RC1 optional wheel"
        ) from error

    if (core_version, observer_version) != SUPPORTED_PROTOTYPE_PAIR:
        raise RuntimeError(
            "unsupported optional Cython observation version pair: "
            f"core={core_version!r}, observer={observer_version!r}; "
            f"candidate expects {SUPPORTED_PROTOTYPE_PAIR!r}"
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
