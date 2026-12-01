# Experimental high-level observed estimator — PR #303

**Not a public, installed API.** This experimental module lives under `experiments/`, not in `pcc.py`, and has no effect on production `fit_predict()`. No P1/P2-08 data or OCI studies were rerun.

## Example (synthetic inputs only)

```python
import numpy as np
from experiments.observed_estimator import ObservedParticleCompetitionAndCooperation

# Symmetric ring graph: 12 nodes, dense padded neighbor width 3.
n = 12
neighbors = np.full((n, 3), -1, dtype=np.int64)
for i in range(n):
    neighbors[i, :2] = ((i - 1) % n, (i + 1) % n)
degree = np.full(n, 2, dtype=np.int64)
labels = np.full(n, -1, dtype=np.int64)
labels[0], labels[6] = 3, 9

model = ObservedParticleCompetitionAndCooperation(impl="numpy")
model.set_graph(neighbors, degree, k_nn=2)
result = model.fit_predict_observed(
    labels, milestones=(0, 1, 10, 31),
    max_iter=31, early_stop=False, seed=71,
)
predictions = result.predictions
snapshots = result.observations
assert result.observed_iterations == (0, 1, 10, 31)
```

The optional function `fit_predict_observed(exact_production_model, ...)` also accepts a `ParticleCompetitionAndCooperation` instance of the *exact original class*, without installing methods or modifying its class.

The facade delegates `set_graph`, `build_graph`, `fit_predict` and fitted attributes to `model.estimator`, which is an exact production instance. Regular `fit_predict()` behavior is unchanged.

## Contract

- Explicit `impl='numpy'|'numba'|'cython'`; no `auto`, fallback or synchronous updates. Only the default Cython cached-rowmax path (when early stopping is on) is exposed through the facade; the low-level `observe_sequential()` continues to offer cached-vs-legacy experimental options.
- `max_iter` must be a nonnegative Python integer and requested checkpoints strictly increasing within 0..`max_iter`; at most 32 observations and 64 MiB of planned snapshot arrays. Rejected schedules and byte budgets fail without propagating or consuming RNG.
- Propagation, label mapping, state initialization and postprocessing are delegated to the unmodified production `fit_predict`. One instance-local `_get_backend_fn` interception is installed for that call and **removed in a finally block**, including on error. Existing custom per-instance dispatch overrides are rejected.
- If snapshot hardening fails *after* a normal fit returns, the facade restores the previous estimator-field identities (the prior fitted state). This rollback does **not** promise reversal of already consumed backend RNG state; runtime allocation errors after propagation are different from budget validation failures before propagation.
- The interceptor explicitly restores the **canonical Cython row-max initialization** that the production estimator selects by callable identity. Numba's postprocessing branch may differ in allocation strategy because its exact function identity is masked; observed final predictions/state must match the production branch before any release.
- Output `ObservedFit(predictions, info, observations, backend, bytes_copied, observed_iterations, backend_details, retained_bytes)` is frozen. The high-level facade now rebuilds each snapshot as an ndarray backed by immutable `bytes`. Calling `setflags(write=True)` on the result or its ndarray `.base` chain fails. This is an ordinary NumPy API guarantee, not a defense against unsafe native memory access.
- `retained_bytes` is the immutable final snapshot payload. `max_bytes` constrains its size; `bytes_copied` retains the original native capture counter. The extra copy means temporary memory can approach **twice** the configured capture limit plus model state; the high-level API has a cost that the low-level observer benchmarks did not include. Source-specific low-level observer outputs remain byte-for-byte unchanged.
- With fewer than two labeled classes, or without a graph, ordinary `fit_predict` returns its normal result/warning with `info=None`, no observations, and zero snapshot bytes. Invalid labels raise the normal production validation error. No observer is required on these no-propagation paths.
- The Cython research extension must be **built explicitly** using `python -m experiments.build_live_cython` before observed Cython fits. No automatic compilation.
- Snapshot indices count completed iterations, before the model's final `owndeg` normalization. The final model fields and returned predictions are production postprocessed values. Cross-backend bitwise/RNG equality is **not** asserted.

## Release gate

The module is strictly an experimental facade, not a replacement for the stable class. Run `test_observed_estimator.py` with Linux/Windows Python 3.10/3.12, including isolated native Cython compilation, and the full regression suite. Verify with ordinary production models and seeded NumPy/Numba next-draw checks. No merge, release or default-enabled observation is authorized by these tests alone.
