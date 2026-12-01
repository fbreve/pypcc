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

**Cython staging compatibility:** The candidate now refuses Cython propagation unless the installed `pcc_step` distribution reports `1.4.0` and the separately installed `pypcc-live-cython` staging distribution reports `1.4.0.dev1`, and the imported `pcc_step_live_research` binary is the exact extension path listed in that wheel's installed RECORD. Rejected versions or untracked local imports fail **before fitting or consuming RNG**. This is a deliberately narrow **prototype gate**: version strings and RECORD ownership do **not** establish cryptographic binary provenance, compilation source integrity or universal ABI safety. In a future v1.5.0, this prerelease pair must be replaced with a new audited core/observer release pair tied to the v1.5.0 source. NEVER publish the dev1 wheel as official. Public distribution also needs controlled release artifacts, SHA-256 and reviewed platform/Python compatibility.

**Cython availability:** The experimental `pypcc-live-cython==1.4.0.dev1` build of [PR #305](https://github.com/fbreve/pypcc/pull/305) is a **staging-only candidate**, not an official published dependency. The older research wheel `pypcc-live-cython-research==0.0.0.dev0` is no longer accepted by this integration prototype. Until there is a reviewed optional binary distribution/install flow, Cython observation is a supported low-level implementation with a clear missing-extension error, **not a one-command install feature**. Production `pcc_step` remains independent. Never distribute wheels built against a different source/ABI version.

**Snapshots:** all high-level snapshots are copies owned by immutable `bytes` buffers, cannot be reopened through NumPy `setflags(write=True)` or their ndarray `.base` chain, and do not share memory with live model state. This is ordinary NumPy immutability, not a security boundary against unsafe native access. The implementation first captures into backend-native buffers and then builds immutable snapshots, which can use **roughly 2× the configured `max_bytes` limit transiently**, plus estimator state and other allocations. The final payload (`retained_bytes`) stays within the limit. Lower-level research observers in PR #303 retain their original snapshot semantics.

**Returned results:** `ObservedFit` includes `predictions`, `info`, `observations`, `backend`, `bytes_copied` (native capture counter), `observed_iterations`, `backend_details`, and `retained_bytes`. A requested milestone is returned only if its iteration was actually reached; early stopping is not changed. NumPy/Numba/Cython have different RNGs, and there is no promise of identical trajectories across them.

**Faults:** invalid schedules or exceeded capture budget fail before native propagation; a post-fit immutable-copy failure restores the previous estimator fields but **cannot undo consumed RNG state**. No graph or fewer than two known classes follows the ordinary no-fit path with empty observations.

**Implementation scope:** copied source-specific observers originate from [#253](https://github.com/fbreve/pypcc/pull/253), [#255](https://github.com/fbreve/pypcc/pull/255), [#256](https://github.com/fbreve/pypcc/pull/256), and the common research adapter from [#303](https://github.com/fbreve/pypcc/pull/303). This candidate includes only minimal runtime code, its tests and one packaging CI, **not** the original research benchmarks, snapshots, journals or OCI infrastructure.

**Release gate:** tests in this branch and a package-install check are mandatory. This draft is not approval to merge, publish a release, repeat P2-08 scientific fits or change the original PCC algorithms.
