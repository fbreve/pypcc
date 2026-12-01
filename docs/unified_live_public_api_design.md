# Proposal: ergonomic opt-in PCC propagation observation

**Status: experimental high-level prototype implemented in a separate research module, not approved for production; [PR #303](https://github.com/fbreve/pypcc/pull/303) remains DRAFT.** The unified dispatcher in `experiments/live_milestones.py` operates on 26 low-level propagation arguments. Users should not have to construct those arrays themselves, and the packaged `fit_predict()` contract must not change silently.

## Recommended future public interface

The current **research-only facade** is `ObservedParticleCompetitionAndCooperation` in `experiments/observed_estimator.py`, which wraps an exact production estimator and offers the separately named method below. The eventual *installed public API* remains a proposal. Use a **separately named** method `fit_predict_observed(labels, *, milestones=(0,1,10), max_observations=16, max_bytes=64*1024*1024, ...fit_parameters)` returning a frozen `ObservedFit(predictions, info, observations, backend, bytes_copied)`. Keep `fit_predict(...)` exactly as it is: predictions-only and no monitoring overhead or allocations. Explicit backend selection (NumPy, Numba or Cython) should be required for any observed fit. `impl='auto'`, fallback to another backend and `update_mode='synchronous'` are **not supported initially** for observations. The selected backend must be provable rather than inferred from a requested name.

Observation must use the same full estimator initialization, label mapping, graph, stopping cadence, validation, one-step RNG stream and post-fit label/ownership processing as production. In particular:

- Check schedule/order, iteration bounds and snapshot memory budget **before any observable RNG mutation**. Cap 32 captures / 64 MiB initially. Allow checkpoint 0, and return only milestones reached if early stop fires.
- Guarantee per-backend *within-run* parity of predictions, all mutable state and stopping, including next RNG behavior where independently observable. Never promise identical RNG trajectories across NumPy/Numba/Cython.
- Preserve original Cython cached-rowmax canonical initialization and legacy mode, compile the isolated observer explicitly and prove its binary/source identity. No production `pcc_step.pyx` hotloop edits or silent Cython→Numba fallback.
- The high-level facade now returns non-aliasing snapshots backed by immutable `bytes`, not merely read-only ndarray views: tests require `setflags(write=True)` to fail through their entire ndarray `.base` chain. Low-level research observers retain their original views. The necessary extra copy causes temporary observation memory to approach roughly 2× the snapshot payload cap, so include that cost in performance and memory evaluations.
- Preserve the existing exception rollback behavior, no-fit (fewer than two known labels) return, label mapping including unknown label `-1`, and `owndeg` normalization. Explicitly define the observed method behavior for no-fit paths.
- Keep the dense padded `neib_list` (padding `-1`) exactly as designed; no CSR migration.
- Enforce no external real-data executions in the research work. Any future scientific study must be separately approved.

## Overhead gate before product integration

The first PR #303 benchmark evaluates **complete `fit_predict()` CPU** on a synthetic 500-node, two-class, symmetrized ring graph (10 active neighbors, dense padded width 16, 24 seeded particles). Uses matched state and prediction hashes, explicit seed, warmups excluded, paired alternating AB/BA order, process CPU clock, and memory-bounded intermediate captures. Both comparison arms use the same instance-local research dispatch wrapper to ensure equivalent estimator post-processing paths. It is **not** a direct benchmark of the installed estimator's default dispatch. The observed path calls the new unified dispatcher, not the backend-specific module directly.

NumPy uses 1,200 iterations and 2 fits per CPU sample; native Numba/Cython use 5,000 iterations and 150 complete fits per sample to reduce Windows CPU clock quantization. Three paired samples, separately on Linux and Windows Python 3.12. Benchmarks fail on mismatched predictions/states and on NumPy/Numba next-RNG fingerprint divergence. For original Cython the native RNG stream is not independently exposed, so do not claim original RNG equality.

Review individual CPU samples, not just medians. No universal overhead threshold can be inferred from synthetic timings. Memory data is limited to snapshot byte counts, not actual peak RSS; build cost, disk export and graph construction are excluded.

## Release decision

Do **not** merge or release merely because synthetic parity and CPU gates pass. The next engineering decision is whether to implement and independently test `fit_predict_observed` in a narrow, opt-in PR with unchanged default behavior. Only then consider a minor release (not a patch release for P2-08).
