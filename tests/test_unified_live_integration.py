"""Within-backend synthetic integration of the unified low-level dispatcher.

No P2-08 UCI data, private snapshots, OCI or extra scientific grants.
The original native propagate callable provides an independent baseline.
"""
import importlib.util
import unittest
import numpy as np

from experiments.live_milestones import observe_sequential


ARG_KEYS = (
    "neib_list", "neib_qt", "labels", "p_grd", "delta_v", "c", "zerovec",
    "part_curnode", "part_label", "part_strength", "dist_table",
    "dominance", "owndeg", "deltap", "dexp", "dom_row", "reduc",
    "dom_list", "dist_list", "prob", "slices", "dist_weights",
    "max_iter", "early_stop", "es_chk", "stop_max",
)
MUTABLE = (
    "part_curnode", "part_strength", "dist_table", "dominance", "owndeg",
    "dom_row", "reduc", "dom_list", "dist_list", "prob", "slices",
)
SNAPSHOT_KEYS = {
    "positions": "part_curnode", "strengths": "part_strength",
    "distances": "dist_table", "dominance": "dominance", "owndeg": "owndeg",
}


def synthetic_case(*, max_iter, early_stop, stuck):
    n, c, p = 8, 2, 2
    graph = np.full((n, 3), -1, dtype=np.int64)
    graph[:, :2] = np.array(
        [[(i - 1) % n, (i + 1) % n] for i in range(n)], dtype=np.int64,
    )
    labels = np.full(n, -1, dtype=np.int64)
    labels[[0, 4]] = [0, 1]
    dominance = np.full((n, c), 0.5, dtype=np.float64, order="F")
    dominance[0] = [1.0, 0.0]
    dominance[4] = [0.0, 1.0]
    distances = np.full((n, p), n - 1, dtype=np.uint8, order="F")
    distances[0, 0] = distances[4, 1] = 0
    return dict(
        neib_list=graph,
        neib_qt=(np.zeros(n, dtype=np.int64) if stuck else
                 np.full(n, 2, dtype=np.int64)),
        labels=labels, p_grd=0.5, delta_v=0.1, c=c,
        zerovec=np.zeros(c, dtype=np.float64),
        part_curnode=np.array([0, 4], dtype=np.int64),
        part_label=np.array([0, 1], dtype=np.int64),
        part_strength=np.ones(p, dtype=np.float64),
        dist_table=distances, dominance=dominance,
        owndeg=np.zeros((n, c), dtype=np.float64, order="F"),
        deltap=1.0, dexp=2.0, dom_row=np.zeros(c),
        reduc=np.zeros(c), dom_list=np.zeros(3),
        dist_list=np.zeros(3), prob=np.zeros(3),
        slices=np.zeros(3),
        dist_weights=1.0 / (np.arange(257, dtype=np.float64) + 1.0) ** 2,
        max_iter=max_iter, early_stop=early_stop,
        es_chk=10, stop_max=1,
    )


def original(backend):
    if backend == "numpy":
        from pcc_numpy import pcc_propagate_numpy
        return pcc_propagate_numpy
    if backend == "numba":
        from pcc_numba import pcc_propagate_numba
        return pcc_propagate_numba
    if backend == "cython":
        from pcc_step import pcc_propagate
        return pcc_propagate
    raise AssertionError(backend)


class UnifiedLiveIntegrationTests(unittest.TestCase):
    def assert_original_parity(self, backend, *, early_stop, stuck, cache=None):
        max_iter = 41 if early_stop else 31
        schedule = (0, 1, 10, 11, 21, 31, 41) if early_stop else (
            0, 1, 10, 11, 21, 31,
        )
        baseline = synthetic_case(
            max_iter=max_iter, early_stop=early_stop, stuck=stuck,
        )
        observed = synthetic_case(
            max_iter=max_iter, early_stop=early_stop, stuck=stuck,
        )
        special = ({"experimental_rowmax_cache": cache}
                   if backend == "cython" else {})
        info = original(backend)(**baseline, seed=71, return_info=True, **special)
        trace = observe_sequential(
            backend, *(observed[key] for key in ARG_KEYS),
            seed=71, milestones=schedule, **special,
        )
        self.assertEqual(dict(trace.info), info)
        self.assertEqual(trace.backend, backend)
        self.assertEqual(
            trace.observed_iterations,
            tuple(i for i in schedule if i <= info["effective_iterations"]),
        )
        for name in MUTABLE:
            with self.subTest(backend=backend, state=name, cache=cache):
                np.testing.assert_array_equal(observed[name], baseline[name])
        self.assertLessEqual(trace.bytes_copied, 64 * 1024 * 1024)
        self.assertEqual(len(trace.milestones), len(trace.observed_iterations))
        for snapshot in trace.milestones:
            prefix = synthetic_case(
                max_iter=snapshot.iteration,
                early_stop=early_stop,
                stuck=stuck,
            )
            original(backend)(**prefix, seed=71, **special)
            for captured, name in SNAPSHOT_KEYS.items():
                with self.subTest(backend=backend, iteration=snapshot.iteration,
                                  captured=captured, cache=cache):
                    np.testing.assert_array_equal(
                        snapshot.arrays[captured], prefix[name],
                    )
                    self.assertFalse(snapshot.arrays[captured].flags.writeable)
                    self.assertFalse(np.shares_memory(
                        snapshot.arrays[captured], observed[name],
                    ))
            if backend == "cython":
                np.testing.assert_array_equal(
                    snapshot.arrays["rowmax"],
                    np.max(prefix["dominance"], axis=1),
                )
                self.assertIsInstance(snapshot.rng_state_uint32, int)
            else:
                self.assertIsNone(snapshot.rng_state_uint32)
        if backend == "cython":
            self.assertIsInstance(trace.backend_details["next_rng_uint32"], int)
            self.assertEqual(
                trace.backend_details["cached_rowmax_enabled"],
                bool(cache and early_stop),
            )
        else:
            self.assertEqual(dict(trace.backend_details), {})

    def test_numpy_and_numba_real_dispatch(self):
        for backend in ("numpy", "numba"):
            for early_stop, stuck in ((False, False), (True, True)):
                with self.subTest(backend=backend, early_stop=early_stop):
                    self.assert_original_parity(
                        backend, early_stop=early_stop, stuck=stuck,
                    )

    @unittest.skipUnless(
        importlib.util.find_spec("pcc_step_live_research") is not None,
        "separate research Cython observer not built in production CI",
    )
    def test_cython_cached_and_legacy_real_dispatch(self):
        for cache in (True, False):
            for early_stop, stuck in ((False, False), (True, True)):
                with self.subTest(cache=cache, early_stop=early_stop):
                    self.assert_original_parity(
                        "cython", early_stop=early_stop,
                        stuck=stuck, cache=cache,
                    )


if __name__ == "__main__":
    unittest.main()
