"""Opt-in dispatcher for three verified sequential live observers.

This API consumes the *low-level propagation arguments*, not a fitted PCC
estimator. Production pcc.py and propagation kernels remain unchanged.
"""
from dataclasses import dataclass
from types import MappingProxyType


_BACKENDS = ("numpy", "numba", "cython")
_CYTHON_OPTIONS = frozenset((
    "experimental_rowmax_cache",
    "experimental_verify_rowmax_cache",
    "experimental_canonical_rowmax_init",
))


@dataclass(frozen=True)
class Snapshot:
    iteration: int
    arrays: object
    rng_state_uint32: object = None  # Only the Cython clone exposes this.


@dataclass(frozen=True)
class ObservationResult:
    backend: str
    info: object
    milestones: tuple
    observed_iterations: tuple
    bytes_copied: int
    backend_details: object


def _validate_request(backend, milestones, max_observations, max_bytes, options):
    # Never use pcc.py's best-effort fallback selection for an observation.
    if type(backend) is not str or backend not in _BACKENDS:
        raise ValueError("backend must be explicitly 'numpy', 'numba' or 'cython'")
    if type(max_observations) is not int or not 1 <= max_observations <= 32:
        raise ValueError("max_observations must be an integer in 1..32")
    if type(max_bytes) is not int or not 0 < max_bytes <= 64 * 1024 * 1024:
        raise ValueError("max_bytes must be an integer in 1..67108864")
    if type(milestones) not in (tuple, list) or not milestones:
        raise ValueError("milestones must be a nonempty tuple/list")
    if len(milestones) > max_observations or any(
        type(v) is not int or v < 0 for v in milestones
    ) or tuple(milestones) != tuple(sorted(set(milestones))):
        raise ValueError("milestones must be increasing, unique nonnegative integers")
    if backend != "cython" and options:
        raise TypeError("Cython-only options cannot be used with this backend")
    if set(options) - _CYTHON_OPTIONS:
        raise TypeError("unsupported Cython observation option")
    if any(type(v) is not bool for v in options.values()):
        raise TypeError("Cython observation options must be booleans")
    return tuple(milestones)


def observe_sequential(
    backend, *propagation_args, milestones=(0, 1, 10), seed=None,
    max_observations=16, max_bytes=64 * 1024 * 1024, **cython_options,
):
    """Observe one *sequential* native propagation without a fallback.

    Pass the same 26 positional propagation arguments as the underlying
    pcc_propagate_* functions, ending in max_iter, early_stop, es_chk,
    stop_max. No estimator is created, and no follow-up fit is initiated.

    The exact original observation implementation performs its own complete
    numerical/input validation and allocates budgeted snapshots before seeding.
    When early stopping fires, only reached milestones are returned. Snapshot
    arrays are read-only views/copies, not a process security boundary.

    The Cython observer requires an explicitly built, separate
    pcc_step_live_research extension (see experiments.build_live_cython).
    It is never compiled automatically or substituted by another backend.
    """
    schedule = _validate_request(
        backend, milestones, max_observations, max_bytes, cython_options,
    )
    if backend == "numpy":
        from pcc_observation_support.live_numpy_milestones import observe_numpy_sequential as run
    elif backend == "numba":
        from pcc_observation_support.live_numba_milestones import observe_numba_sequential as run
    else:
        from pcc_observation_support.live_cython_milestones import observe_cython_sequential as run

    observed = run(
        *propagation_args, seed=seed, milestones=schedule,
        max_observations=max_observations, max_bytes=max_bytes,
        **cython_options,
    )
    # Common schema only; preserve native arrays without making new copies.
    snapshots = tuple(
        Snapshot(s.iteration, s.arrays, getattr(s, "rng_state_uint32", None))
        for s in observed.milestones
    )
    indices = tuple(observed.observed_iterations)
    if (indices != tuple(s.iteration for s in snapshots)
            or not set(indices).issubset(schedule)
            or indices != tuple(sorted(set(indices)))):
        raise RuntimeError("observer returned inconsistent milestone indices")
    if (type(observed.bytes_copied) is not int
            or observed.bytes_copied < 0 or observed.bytes_copied > max_bytes):
        raise RuntimeError("observer returned an invalid snapshot byte count")
    details = {}
    if backend == "cython":
        details = {
            "final_rng_state_uint32": observed.final_rng_state_uint32,
            "next_rng_uint32": observed.next_rng_uint32,
            "cached_rowmax_enabled": observed.cached_rowmax_enabled,
        }
    return ObservationResult(
        backend, observed.info, snapshots, indices,
        observed.bytes_copied, MappingProxyType(details),
    )
