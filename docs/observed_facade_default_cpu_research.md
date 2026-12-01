# Production default versus experimental observed facade — synthetic CPU

This workflow measures an unmodified exact `ParticleCompetitionAndCooperation(impl=...)` and the experimental high-level `ObservedParticleCompetitionAndCooperation` facade with the same graph, labels, seed, and `fit_predict` parameters. No per-instance override is installed on the default arm. It checks the selected baseline backend explicitly to exclude silent fallback.

- NumPy: 1,200 iterations, 2 fits/batch; Numba/Cython: 3,500 iterations, 100 fits/batch; 3 AB/BA paired samples after separate warmups. Linux/Windows Python 3.12.
- The graph is a synthetic 500-node symmetric ring with 24 labeled nodes and the intentional dense `neib_list` padding. No official UCI/P2-08 case is loaded.
- Prediction hash and defined final-state hash checked exactly for every pair; NumPy/Numba next-draw checks are within-backend; Cython baseline does not expose native RNG for independent comparison.
- Wall time, graph construction, compilation, file serialization and peak-RSS are excluded. CPU process time, including estimator initialization and observation allocations during `fit_predict`, is reported.
- The facade uses the separately compiled pinned research Cython clone. The default estimator uses its normal production Cython extension and exact canonical cache optimization.

Do not infer universal overhead or speed ranking from this shared-runner pilot. No production integration or P2-08 scientific repeat is authorized.
