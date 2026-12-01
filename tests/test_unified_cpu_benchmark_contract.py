"""No-fit, deterministic input-contract checks for the CPU benchmark."""
import unittest
import numpy as np
from experiments.bench_unified_live_fullfit import fixture, benchmark


class UnifiedBenchmarkPreflight(unittest.TestCase):
    def test_synthetic_dense_neighbor_structure(self):
        neighbors, degree, labels = fixture()
        self.assertEqual(neighbors.shape, (500, 16))
        self.assertTrue(np.all(neighbors[:, 10:] == -1))
        self.assertTrue(np.all(degree == 10))
        self.assertEqual(int(np.sum(labels == 0)), 12)
        self.assertEqual(int(np.sum(labels == 1)), 12)
        self.assertEqual(int(np.sum(labels == -1)), 476)
        self.assertTrue(np.all(labels[:24:2] == 0))
        self.assertTrue(np.all(labels[250:274:2] == 1))

    def test_invalid_sizes_rejected_without_fit(self):
        for args in ((47, 12), (1501, 12), (500, 2), (500, 126)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                fixture(*args)

    def test_invalid_backend_rejected_without_fit(self):
        for backend in ("auto", "CUDA", "", None):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                benchmark(backend)

    def test_invalid_modes_rejected_without_fit(self):
        for backend, mode in (("numpy", "early-cached"),
                              ("numba", "early-legacy"),
                              ("cython", "other")):
            with self.subTest(backend=backend, mode=mode):
                with self.assertRaises(ValueError):
                    benchmark(backend, mode=mode)

    def test_invalid_repetitions_or_iterations_rejected_without_fit(self):
        for kwargs in ({"iterations": 99}, {"iterations": 10001},
                       {"repeats": 1}, {"repeats": 6},
                       {"fits": 0}, {"fits": 201}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                benchmark("numpy", **kwargs)


if __name__ == "__main__":
    unittest.main()
