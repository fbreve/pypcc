"""Explicitly opt-in PCC observation companion API, separately importable.

Wraps an *exact* production ParticleCompetitionAndCooperation instance, so
fit_predict(), class-state initialization, canonical Cython row-max setup and
ordinary return types stay on the production implementation. The observer is
only installed on this one instance during a single observed fit.
"""
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from pcc import ParticleCompetitionAndCooperation
from pcc_observation_support.live_milestones import Snapshot, observe_sequential, _validate_request
from pcc_observation_support.cython_compat import require_compatible_cython_wheel


@dataclass(frozen=True)
class ObservedFit:
    predictions: object
    info: object
    observations: tuple
    backend: str
    bytes_copied: int
    observed_iterations: tuple
    backend_details: object
    retained_bytes: int = 0  # final immutable snapshot payload


def _immutable_snapshots(snapshots, max_bytes):
    """Freeze snapshot values into immutable bytes-backed NumPy arrays.

    Source observers intentionally expose read-only ndarray views/copies that
    can still be reopened for writing via setflags or their .base chains.
    High-level snapshots therefore receive a second independent copy with a
    bytes backing that cannot be made writeable through ordinary NumPy APIs.
    The native copies and frozen copies temporarily coexist: the memory peak
    may approach 2*max_bytes plus estimator inputs and allocator overhead.
    """
    frozen = []
    retained = 0
    for snap in snapshots:
        arrays = {}
        for name, source in snap.arrays.items():
            if not isinstance(source, np.ndarray) or source.dtype.hasobject:
                raise TypeError("unsupported snapshot array type")
            retained += source.nbytes
            if retained > max_bytes:
                raise RuntimeError("immutable snapshot payload exceeds max_bytes")
            array = np.frombuffer(
                source.tobytes(order="C"), dtype=source.dtype,
            ).reshape(source.shape)
            if array.flags.writeable or np.shares_memory(array, source):
                raise RuntimeError("immutable snapshot backing invariant failed")
            arrays[name] = array
        frozen.append(Snapshot(
            snap.iteration, MappingProxyType(arrays),
            snap.rng_state_uint32,
        ))
    return tuple(frozen), retained


def _requested_backend(model):
    if type(model) is not ParticleCompetitionAndCooperation:
        raise TypeError("expected an exact production PCC estimator")
    if type(model.impl) is not str or model.impl not in (
        "numpy", "numba", "cython"
    ):
        raise ValueError("observed fits require an explicit backend, not auto")
    if model.update_mode != "sequential":
        raise ValueError("live observation supports sequential updates only")
    # Existing instance-level research hooks must not be silently overwritten.
    if "_get_backend_fn" in model.__dict__:
        raise RuntimeError("an instance backend override is already installed")
    return model.impl


def _can_propagate(model, labels):
    """Inspect only whether ordinary fit_predict would enter propagation.

    Leave all user-input errors and no-fit warnings to production fit_predict.
    No RNG, graph, model state, or backend selection is mutated here.
    """
    if model.neib_list is None or model.neib_qt is None:
        return False
    shape = np.shape(labels)
    if len(shape) != 1 or shape[0] != model.neib_list.shape[0]:
        return False
    from pcc_validation import validate_finite
    try:
        validate_finite("labels", labels)
        model._check_int64_conversion_range("labels", labels)
        numeric = np.ascontiguousarray(labels, dtype=np.int64)
    except (ValueError, TypeError, OverflowError):
        return False
    known = np.unique(numeric)
    return np.count_nonzero(known != -1) >= 2


def _require_exact_backend(model, backend):
    """Avoid the production resolver's intentional cython/numba fallbacks."""
    resolved = model._get_backend_fn()
    if backend == "numpy":
        from pcc_numpy import pcc_propagate_numpy as expected
    elif backend == "numba":
        from pcc_numba import pcc_propagate_numba as expected
    else:
        from pcc_step import pcc_propagate as expected
    if resolved is not expected:
        raise RuntimeError("requested observation backend is unavailable; no fallback")
    if backend == "cython":
        # Never auto-compile and never start a fit with no observer module.
        try:
            from pcc_step_live_research import pcc_propagate as research
        except ImportError as error:
            raise RuntimeError(
                "a compatible optional Cython observer wheel must be installed explicitly"
            ) from error
        if not callable(research):
            raise RuntimeError("Cython observer is not callable")
        import pcc_step_live_research as native_observer
        require_compatible_cython_wheel(native_observer)


def fit_predict_observed(
    model, labels, *, milestones=(0, 1, 10), max_observations=16,
    max_bytes=64 * 1024 * 1024, p_grd=0.5, delta_v=0.1, deltap=1.0,
    dexp=2.0, max_iter=500000, early_stop=True, es_chk=2000, seed=None,
):
    """Run one normal initialized PCC fit with bounded live snapshots.

    This opt-in function complements the unmodified production estimator.
    It leaves the original fit_predict method and global backends untouched.
    High-level snapshot arrays are backed by immutable bytes.
    """
    backend = _requested_backend(model)
    schedule = _validate_request(
        backend, milestones, max_observations, max_bytes, {},
    )
    if type(max_iter) is not int or max_iter < 0:
        raise ValueError("observed max_iter must be a nonnegative integer")
    if schedule[-1] > max_iter:
        raise ValueError("observation milestone exceeds max_iter")

    params = dict(
        p_grd=p_grd, delta_v=delta_v, deltap=deltap, dexp=dexp,
        max_iter=max_iter, early_stop=early_stop, es_chk=es_chk, seed=seed,
    )
    # Preserve ordinary no-graph and fewer-than-two-class semantics; these
    # paths must not require a compiled live observer or install any hook.
    if not _can_propagate(model, labels):
        predictions = model.fit_predict(labels, **params)
        return ObservedFit(
            predictions, None, (), backend, 0, (), MappingProxyType({}),
        )

    _require_exact_backend(model, backend)
    reports = []

    def observed_dispatch(*args, **kwargs):
        if reports:
            raise RuntimeError("more than one propagation attempted")
        if backend == "cython" and bool(args[23]):
            # Production __labelPropagation recognizes the *function identity*
            # of pcc_step.pcc_propagate. A local wrapper masks that identity:
            # restore its canonical row-max initialization for this exact
            # base-class model, with identical one-hot/uniform initial state.
            kwargs["experimental_canonical_rowmax_init"] = True
        result = observe_sequential(
            backend, *args, milestones=schedule,
            max_observations=max_observations, max_bytes=max_bytes,
            **kwargs,
        )
        reports.append(result)
        return None

    # The normal fit has its own rollback on propagation errors. Snapshot
    # hardening happens *after* the fit returns successfully, so preserve the
    # prior fitted object state against any subsequent conversion exception.
    previous_state = model.__dict__.copy()
    model.__dict__["_get_backend_fn"] = lambda: observed_dispatch
    try:
        predictions = model.fit_predict(labels, **params)
    finally:
        del model.__dict__["_get_backend_fn"]

    try:
        if len(reports) != 1:
            raise RuntimeError("normal PCC fit did not invoke one observer")
        report = reports[0]
        immutable, retained = _immutable_snapshots(
            report.milestones, max_bytes,
        )
    except Exception:
        model.__dict__.clear()
        model.__dict__.update(previous_state)
        raise

    return ObservedFit(
        predictions, report.info, immutable, backend,
        report.bytes_copied, report.observed_iterations,
        report.backend_details, retained,
    )


class ObservedParticleCompetitionAndCooperation:
    """A transparent opt-in facade over one *exact* production PCC instance.

    Delegates normal methods/attributes to the wrapped instance. Only the
    separately named fit_predict_observed method adds observation. The
    ordinary fit_predict remains the unmodified production implementation.
    """

    def __init__(self, impl, n_jobs=None, update_mode="sequential"):
        if type(impl) is not str or impl not in ("numpy", "numba", "cython"):
            raise ValueError("explicit 'numpy', 'numba' or 'cython' required")
        if update_mode != "sequential":
            raise ValueError("observed wrapper requires sequential mode")
        self.estimator = ParticleCompetitionAndCooperation(
            impl=impl, n_jobs=n_jobs, update_mode=update_mode,
        )

    def __getattr__(self, name):
        return getattr(self.estimator, name)

    def fit_predict_observed(
        self, labels, *, milestones=(0, 1, 10), max_observations=16,
        max_bytes=64 * 1024 * 1024, p_grd=0.5, delta_v=0.1, deltap=1.0,
        dexp=2.0, max_iter=500000, early_stop=True, es_chk=2000, seed=None,
    ):
        return fit_predict_observed(
            self.estimator, labels, milestones=milestones,
            max_observations=max_observations, max_bytes=max_bytes,
            p_grd=p_grd, delta_v=delta_v, deltap=deltap, dexp=dexp,
            max_iter=max_iter, early_stop=early_stop, es_chk=es_chk,
            seed=seed,
        )
