# Unified live observation — research-only integration

Draft integration of the exact original NumPy (#253), Numba (#255) and Cython (#256) live observers under a common low-level interface.

Use `from experiments.live_milestones import observe_sequential` and call `observe_sequential('numpy', *args, milestones=(0,1,10), seed=123)` with the same 26 positional native propagation arguments required by `pcc_propagate_*`. Choose `numpy`, `numba`, or `cython` explicitly; `auto` and all fallback are rejected.

The result exposes `backend`, `info`, `milestones`, `observed_iterations`, `bytes_copied`, and `backend_details`. Common snapshots contain `positions`, `strengths`, `distances`, `dominance`, and `owndeg`. The Cython observer additionally exports `rowmax` and native xorshift32 state; these RNG fields are not comparable to NumPy/Numba state.

To use Cython, explicitly build the isolated research extension by running `python -m experiments.build_live_cython` from an environment with a compatible Cython/compiler/NumPy installation. The source generator checks the exact original `pcc_step.pyx` Git blob and preserves both hotloops. Importing the dispatcher never compiles or chooses fallback.

**Boundary:** Not part of the installed `ParticleCompetitionAndCooperation.fit_predict()` API, not a production change, and not approval to repeat the 72 certified P2-08 cases. The source-specific observers keep their existing validations, budgeted snapshots (maximum 32 milestones/64 MiB) and original early-stopping semantics. NumPy read-only views are not a security boundary against access to writable backing arrays.

**Provenance:** four copied research sources are the exact Git blobs from #253/#255/#256, respectively:

- `experiments/live_numpy_milestones.py`: `d642bd0f329eceb4f3dc3111b5f8c91f0e085cac`
- `experiments/live_numba_milestones.py`: `e10942e96be623d47d5537d45bd365f366bba548`
- `experiments/live_cython_milestones.py`: `281daf0e66a567e587d0bd3e21dc34329a234b95`
- `experiments/build_live_cython.py`: `d30e9b85419b8f31cd5f677f848357fb121d316f`

Local mock-only dispatcher contract tests cover validation, exact selection and result normalization; they do not run a fit. **Before a public API or merge**, verify current-master observed/unobserved complete-state, stopping and subsequent RNG parity on Linux/Windows, native Cython legacy/cached paths, CPU/memory overhead and production regression; do not claim these were retested by this integration.

Leave production `pcc.py`, kernels, graph, stopping logic, OCI, P1 and release metadata unchanged.
