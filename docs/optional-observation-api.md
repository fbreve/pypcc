# Optional propagation observation API (candidate, draft)

This is a **separately imported companion API**, not a change to the default behavior, return type, or performance of `ParticleCompetitionAndCooperation.fit_predict()`. It is a candidate for a future minor release, not yet merged or published.

```python
import numpy as np
from pcc_observation import ObservedParticleCompetitionAndCooperation

n = 12
neighbors = np.full((n, 3), -1, dtype=np.int64)
for i in range(n):
    neighbors[i, :2] = ((i - 1) % n, (i + 1) % n)
degree = np.full(n, 2, dtype=np.int64)
labels = np.full(n, -1, dtype=np.int64)
labels[0], labels[6] = 3, 9

model = ObservedParticleCompetitionAndCooperation(impl="numpy")
model.set_graph(neighbors, degree, k_nn=2)
report = model.fit_predict_observed(
    labels, milestones=(0, 1, 10, 31), seed=71,
    max_iter=31, early_stop=False,
)
print(report.predictions, report.observed_iterations)
```

Alternatively call `pcc_observation.fit_predict_observed(model, labels, ...)` with a **real production PCC instance**: `model = ParticleCompetitionAndCooperation(impl="numpy")`. The companion class is a facade, not a subclass, and delegates attribute *reads* through `__getattr__`; for explicit mutable configuration, operate on its `.estimator` or construct the production instance and use the companion function. The `fit_predict` method remains unchanged.

**Scope:** sequential propagation only, exactly selected backend `numpy`, `numba` or `cython`. Automatic backend selection, synchronous updates, and backend fallback are rejected rather than silently changing results. NumPy uses the base package; Numba requires the existing optional `[numba]` extra. Cython observation requires a **separately installed, compatible** `pcc_step_live_research` native extension, never compiled or fetched automatically.

**Cython final-version candidate (UNPUBLISHED):** The integrated candidate permits exactly `pcc_step==1.5.0` together with the separately installed `pypcc-live-cython==1.5.0`. Earlier `1.5.0rc1`, `1.4.0.dev1`, and `0.0.0.dev0` optional distributions are rejected before fitting or drawing RNG. The imported native extension must be the file recorded by the optional wheel. Version matching and wheel RECORD checks alone do **not** authenticate software provenance, certify all ABIs, or authorize release. The final candidate must pass its own rebuilt CI before any publication decision.

**Cython availability:** No stable package or one-command installation channel has been published by this branch. CI constructs unpublished 1.5.0 wheel candidates and uploads metadata-only audit manifests, not binary artifacts. The core `pcc_step` remains independent; the optional native import is `pcc_step_live_research`. See `docs/v1.5.0-final-validation.md` for the final candidate's gates.

**Snapshots:** all high-level snapshots are copies owned by immutable `bytes` buffers, cannot be reopened through NumPy `setflags(write=True)` or their ndarray `.base` chain, and do not share memory with live model state. This is ordinary NumPy immutability, not a security boundary against unsafe native access. The implementation first captures into backend-native buffers and then builds immutable snapshots, which can use **roughly 2× the configured `max_bytes` limit transiently**, plus estimator state and other allocations. The final payload (`retained_bytes`) stays within the limit. Lower-level research observers in PR #303 retain their original snapshot semantics.

**Returned results:** `ObservedFit` includes `predictions`, `info`, `observations`, `backend`, `bytes_copied` (native capture counter), `observed_iterations`, `backend_details`, and `retained_bytes`. A requested milestone is returned only if its iteration was actually reached; early stopping is not changed. NumPy/Numba/Cython have different RNGs, and there is no promise of identical trajectories across them.

**Faults:** invalid schedules or exceeded capture budget fail before native propagation; a post-fit immutable-copy failure restores the previous estimator fields but **cannot undo consumed RNG state**. No graph or fewer than two known classes follows the ordinary no-fit path with empty observations.

**Implementation scope:** copied source-specific observers originate from [#253](https://github.com/fbreve/pypcc/pull/253), [#255](https://github.com/fbreve/pypcc/pull/255), [#256](https://github.com/fbreve/pypcc/pull/256), and the common research adapter from [#303](https://github.com/fbreve/pypcc/pull/303). This candidate includes only minimal runtime code, its tests and one packaging CI, **not** the original research benchmarks, snapshots, journals or OCI infrastructure.

**Release gate:** tests in this branch and a package-install check are mandatory. This draft is not approval to merge, publish a release, repeat P2-08 scientific fits or change the original PCC algorithms.
