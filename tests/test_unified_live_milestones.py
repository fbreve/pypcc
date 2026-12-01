"""Contract tests; intentionally no PCC fits, native imports or Docker."""
import sys
import types
import unittest
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

from experiments.live_milestones import observe_sequential


class UnifiedObserverContractTests(unittest.TestCase):
    def _mock_observer(self, backend, *, break_indices=False, oversized=False):
        module_name = f"experiments.live_{backend}_milestones"
        module = types.ModuleType(module_name)
        calls = []

        def run(*args, **kwargs):
            calls.append((args, kwargs))
            if backend == "cython":
                snapshot = SimpleNamespace(
                    iteration=0, arrays=MappingProxyType({}), rng_state_uint32=17,
                )
                additional = dict(
                    final_rng_state_uint32=21, next_rng_uint32=42,
                    cached_rowmax_enabled=True,
                )
            else:
                snapshot = SimpleNamespace(iteration=0, arrays=MappingProxyType({}))
                additional = {}
            return SimpleNamespace(
                info=MappingProxyType({"iterations": 3}),
                milestones=(snapshot,),
                observed_iterations=(1,) if break_indices else (0,),
                bytes_copied=65 * 1024 * 1024 if oversized else 20,
                **additional,
            )

        setattr(module, f"observe_{backend}_sequential", run)
        return module_name, module, calls

    def test_all_backends_use_only_explicit_native_dispatch(self):
        for backend in ("numpy", "numba", "cython"):
            with self.subTest(backend=backend):
                name, module, calls = self._mock_observer(backend)
                with patch.dict(sys.modules, {name: module}):
                    result = observe_sequential(
                        backend, "original-low-level-arrays", seed=7,
                        milestones=(0, 1, 10),
                    )
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][0], ("original-low-level-arrays",))
                self.assertEqual(calls[0][1]["seed"], 7)
                self.assertEqual(calls[0][1]["milestones"], (0, 1, 10))
                self.assertEqual(result.backend, backend)
                self.assertEqual(result.observed_iterations, (0,))
                self.assertEqual(result.milestones[0].iteration, 0)
                self.assertEqual(result.bytes_copied, 20)
                if backend == "cython":
                    self.assertEqual(result.milestones[0].rng_state_uint32, 17)
                    self.assertEqual(result.backend_details["next_rng_uint32"], 42)
                else:
                    self.assertIsNone(result.milestones[0].rng_state_uint32)
                    self.assertEqual(dict(result.backend_details), {})

    def test_explicit_backend_only(self):
        for backend in ("auto", "CUDA", "Numba", "", None, True, 3):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                observe_sequential(backend)

    def test_invalid_milestones_before_import_or_execution(self):
        for schedule in ((), (1, 0), (0, 0), (-1,), (True,), (0, 2.5)):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                observe_sequential("numpy", milestones=schedule)

    def test_invalid_limits(self):
        for kwargs in ({"max_bytes": 0}, {"max_bytes": True},
                       {"max_observations": 33}, {"max_observations": False},
                       {"max_observations": 1, "milestones": (0, 1)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                observe_sequential("cython", **kwargs)

    def test_cython_options_only_for_cython(self):
        with self.assertRaises(TypeError):
            observe_sequential("numpy", experimental_rowmax_cache=True)
        with self.assertRaises(TypeError):
            observe_sequential("numba", experimental_rowmax_cache=False)
        with self.assertRaises(TypeError):
            observe_sequential("cython", experimental_rowmax_cache=1)
        with self.assertRaises(TypeError):
            observe_sequential("cython", unrelated_option=True)

    def test_cython_options_are_forwarded_without_fallback(self):
        name, module, calls = self._mock_observer("cython")
        with patch.dict(sys.modules, {name: module}):
            observe_sequential("cython", experimental_rowmax_cache=False)
        self.assertIs(calls[0][1]["experimental_rowmax_cache"], False)

    def test_bad_observer_result_is_rejected(self):
        for backend in ("numpy", "numba", "cython"):
            for key in ("break_indices", "oversized"):
                with self.subTest(backend=backend, key=key):
                    name, module, _ = self._mock_observer(backend, **{key: True})
                    with patch.dict(sys.modules, {name: module}):
                        with self.assertRaises(RuntimeError):
                            observe_sequential(backend)


if __name__ == "__main__":
    unittest.main()
