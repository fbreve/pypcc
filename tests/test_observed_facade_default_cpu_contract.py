"""No-fit config validation for actual estimator-versus-facade benchmark."""
import unittest
from experiments.bench_observed_facade_default import _check_options

class BenchmarkContract(unittest.TestCase):
    def test_supported(self):
        for backend, mode in (
            ("numpy", "no-stop"), ("numba", "no-stop"),
            ("cython", "no-stop"), ("cython", "early-cached"),
        ):
            _check_options(backend, mode, 500, 5000, 75, 3)

    def test_rejections_no_fit(self):
        items = [
            ("auto", "no-stop", 500, 5000, 75, 3),
            ("numpy", "early-cached", 500, 5000, 75, 3),
            ("cython", "legacy", 500, 5000, 75, 3),
            ("numba", "no-stop", 0, 5000, 75, 3),
            ("numba", "no-stop", 500, 99, 75, 3),
            ("numba", "no-stop", 500, 5000, 0, 3),
            ("numba", "no-stop", 500, 5000, 75, 1),
        ]
        for item in items:
            with self.subTest(item=item), self.assertRaises(ValueError):
                _check_options(*item)

if __name__ == "__main__":
    unittest.main()
