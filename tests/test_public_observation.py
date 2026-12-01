"""Installed API synthetic parity and failure-rollback tests.

No P1/P2-08 datasets, no OCI and no real research campaign.
"""
import importlib.util
import unittest
import warnings
from unittest.mock import patch
import numpy as np
from pcc import ParticleCompetitionAndCooperation
from pcc_observation import (
    ObservedParticleCompetitionAndCooperation, fit_predict_observed,
)


def synthetic_graph(stuck=False):
    n = 12
    neighbors = np.full((n, 4), -1, dtype=np.int64)
    for i in range(n):
        neighbors[i, :2] = [(i - 1) % n, (i + 1) % n]
    degrees = (np.zeros(n, dtype=np.int64) if stuck
               else np.full(n, 2, dtype=np.int64))
    labels = np.full(n, -1, dtype=np.int64)
    labels[[0, 6]] = [3, 9]
    return neighbors, degrees, labels


def model_pair(backend, *, stuck=False):
    graph, degrees, labels = synthetic_graph(stuck)
    baseline = ParticleCompetitionAndCooperation(impl=backend)
    observed = ObservedParticleCompetitionAndCooperation(impl=backend)
    baseline.set_graph(graph, degrees, k_nn=2)
    observed.set_graph(graph, degrees, k_nn=2)
    return baseline, observed, labels


def assert_equal_final(testcase, baseline, observed):
    np.testing.assert_array_equal(baseline.node.label, observed.node.label)
    np.testing.assert_array_equal(baseline.node.dominance, observed.node.dominance)
    np.testing.assert_array_equal(baseline.owndeg, observed.owndeg)
    for name in ("homenode", "curnode", "label", "strength", "dist_table"):
        with testcase.subTest(array=name):
            np.testing.assert_array_equal(
                getattr(baseline.part, name), getattr(observed.part, name)
            )
    # Some scratch buffers use np.empty and may remain uninitialized.
    # They are implementation workspaces, not defined final-state outputs.


class ObservedEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.numpy_random_state = np.random.get_state()

    def tearDown(self):
        np.random.set_state(self.numpy_random_state)

    def _assert_equivalence(self, backend, *, early_stop=False, stuck=False):
        baseline, observed, labels = model_pair(backend, stuck=stuck)
        options = dict(
            max_iter=31 if not early_stop else 41, early_stop=early_stop,
            es_chk=10, seed=71,
        )
        milestones = (0, 1, 11, 21, 31) if not early_stop else (
            0, 1, 11, 21, 31, 41
        )
        if backend == "numpy":
            expected = baseline.fit_predict(labels, **options)
            rng_expected = np.random.get_state()
            next_expected = np.random.random()
            trace = observed.fit_predict_observed(
                labels, milestones=milestones, **options
            )
            rng_observed = np.random.get_state()
            next_observed = np.random.random()
            self.assertEqual(rng_expected[0], rng_observed[0])
            np.testing.assert_array_equal(rng_expected[1], rng_observed[1])
            self.assertEqual(rng_expected[2:], rng_observed[2:])
            self.assertEqual(next_expected, next_observed)
        elif backend == "numba":
            from numba import njit

            @njit
            def next_native_random():
                return np.random.random()
            expected = baseline.fit_predict(labels, **options)
            next_expected = next_native_random()
            trace = observed.fit_predict_observed(
                labels, milestones=milestones, **options
            )
            self.assertEqual(next_expected, next_native_random())
        else:
            expected = baseline.fit_predict(labels, **options)
            trace = observed.fit_predict_observed(
                labels, milestones=milestones, **options
            )

        self.assertEqual(trace.backend, backend)
        np.testing.assert_array_equal(expected, trace.predictions)
        assert_equal_final(self, baseline, observed)
        self.assertEqual(
            trace.observed_iterations,
            tuple(i for i in milestones if i <= trace.info["effective_iterations"]),
        )
        self.assertEqual(len(trace.observations), len(trace.observed_iterations))
        self.assertGreater(trace.bytes_copied, 0)
        self.assertNotIn("_get_backend_fn", observed.estimator.__dict__)
        self.assertEqual(
            type(observed.estimator), ParticleCompetitionAndCooperation,
        )
        for snap in trace.observations:
            self.assertIn("dominance", snap.arrays)
            self.assertFalse(snap.arrays["dominance"].flags.writeable)
            self.assertFalse(np.shares_memory(
                snap.arrays["dominance"], observed.node.dominance,
            ))

    def test_numpy_normal_and_early_stop(self):
        for early_stop, stuck in ((False, False), (True, True)):
            with self.subTest(early_stop=early_stop):
                self._assert_equivalence("numpy", early_stop=early_stop,
                                         stuck=stuck)

    def test_numba_normal_and_early_stop(self):
        if importlib.util.find_spec("numba") is None:
            self.skipTest("optional Numba is unavailable")
        for early_stop, stuck in ((False, False), (True, True)):
            with self.subTest(early_stop=early_stop):
                self._assert_equivalence("numba", early_stop=early_stop,
                                         stuck=stuck)

    @unittest.skipUnless(
        importlib.util.find_spec("pcc_step_live_research") is not None,
        "separate research Cython observer not compiled",
    )
    def test_cython_normal_and_cached_early_stop(self):
        for early_stop, stuck in ((False, False), (True, True)):
            with self.subTest(early_stop=early_stop):
                self._assert_equivalence("cython", early_stop=early_stop,
                                         stuck=stuck)

    def test_no_fit_returns_normal_prediction_and_no_observations(self):
        baseline, observed, labels = model_pair("numpy")
        labels[:] = -1
        labels[0] = 3
        with warnings.catch_warnings(record=True):
            normal = baseline.fit_predict(labels, max_iter=0, seed=71)
            trace = observed.fit_predict_observed(
                labels, max_iter=0, milestones=(0,), seed=71,
            )
        self.assertIs(trace.predictions, labels)
        self.assertIs(normal, labels)
        self.assertIsNone(trace.info)
        self.assertEqual(trace.observations, ())
        self.assertEqual(trace.bytes_copied, 0)
        self.assertEqual(trace.retained_bytes, 0)
        self.assertIsNone(observed.part)
        self.assertNotIn("_get_backend_fn", observed.estimator.__dict__)

    def test_missing_graph_preserves_original_return(self):
        model = ObservedParticleCompetitionAndCooperation(impl="numpy")
        result = model.fit_predict_observed(
            np.array([-1, 0]), max_iter=0, milestones=(0,),
        )
        self.assertEqual(result.predictions, -1)
        self.assertEqual(result.observations, ())

    def test_schedule_is_rejected_before_model_mutation(self):
        baseline, observed, labels = model_pair("numpy")
        before = dict(observed.estimator.__dict__)
        for requested in ((0, 0), (10, 1), (0, 50), (), (True,)):
            with self.subTest(requested=requested), self.assertRaises(ValueError):
                observed.fit_predict_observed(
                    labels, max_iter=31, milestones=requested, seed=71,
                )
            self.assertEqual(set(observed.estimator.__dict__), set(before))
            self.assertIsNone(observed.part)

    def test_budget_failure_rolls_back_and_removes_dispatch(self):
        baseline, observed, labels = model_pair("numpy")
        before = dict(observed.estimator.__dict__)
        expected_rng = np.random.get_state()
        with self.assertRaises(ValueError):
            observed.fit_predict_observed(
                labels, max_iter=31, milestones=(0, 1, 10),
                max_bytes=1, seed=71,
            )
        self.assertNotIn("_get_backend_fn", observed.estimator.__dict__)
        self.assertEqual(set(observed.estimator.__dict__), set(before))
        self.assertIsNone(observed.part)
        actual_rng = np.random.get_state()
        self.assertEqual(expected_rng[0], actual_rng[0])
        np.testing.assert_array_equal(expected_rng[1], actual_rng[1])
        self.assertEqual(expected_rng[2:], actual_rng[2:])

    def test_missing_optional_cython_wheel_never_falls_back(self):
        from unittest.mock import patch
        import sys
        _, observed, labels = model_pair("cython")
        old_keys = set(observed.estimator.__dict__)
        with patch.dict(sys.modules, {"pcc_step_live_research": None}):
            with self.assertRaisesRegex(RuntimeError, "installed explicitly"):
                observed.fit_predict_observed(
                    labels, seed=71, max_iter=31, early_stop=False,
                    milestones=(0, 1, 10),
                )
        self.assertEqual(set(observed.estimator.__dict__), old_keys)
        self.assertNotIn("_get_backend_fn", observed.estimator.__dict__)

    def test_cython_version_guard_rejects_unexpected_core_before_fit(self):
        from pcc_observation_support.cython_compat import (
            require_compatible_cython_wheel,
        )
        from types import SimpleNamespace
        from importlib import metadata

        native = SimpleNamespace(__file__="pcc_step_live_research.fake.so")
        # The test needs both version and distribution stubs: otherwise an
        # absent optional wheel correctly fails at the earlier missing-wheel
        # admission check, before the intended version mismatch assertion.
        with patch.object(metadata, "version", side_effect=["9.9.9", "1.5.0"]), \
             patch.object(metadata, "distribution", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "unsupported.*version pair"):
                require_compatible_cython_wheel(native)

    def test_old_research_distribution_version_is_rejected(self):
        from pcc_observation_support.cython_compat import (
            require_compatible_cython_wheel,
        )
        from types import SimpleNamespace
        from importlib import metadata

        native = SimpleNamespace(__file__="pcc_step_live_research.fake.so")
        with patch.object(
            metadata, "version",
            side_effect=["1.5.0", "0.0.0.dev0"],
        ), patch.object(metadata, "distribution", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "unsupported.*version pair"):
                require_compatible_cython_wheel(native)

    def test_cython_wheel_guard_rejects_old_staging_pair(self):
        from pcc_observation_support.cython_compat import require_compatible_cython_wheel
        from types import SimpleNamespace
        from importlib import metadata
        native = SimpleNamespace(__file__="pcc_step_live_research.fake.so")
        with patch.object(metadata, "version", side_effect=["1.4.0", "1.4.0.dev1"]), \
             patch.object(metadata, "distribution", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "unsupported.*version pair"):
                require_compatible_cython_wheel(native)

    def test_cython_wheel_guard_rejects_rc1_pair(self):
        from pcc_observation_support.cython_compat import require_compatible_cython_wheel
        from types import SimpleNamespace
        from importlib import metadata
        native = SimpleNamespace(__file__="pcc_step_live_research.fake.so")
        with patch.object(metadata, "version", side_effect=["1.5.0rc1", "1.5.0rc1"]), \
             patch.object(metadata, "distribution", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "unsupported.*version pair"):
                require_compatible_cython_wheel(native)

    def test_cython_wheel_guard_rejects_untracked_extension(self):
        from pcc_observation_support.cython_compat import (
            require_compatible_cython_wheel,
        )
        from types import SimpleNamespace
        from importlib import metadata
        from pathlib import Path

        class FakeDist:
            files = ("pcc_step_live_research.cpython-312-x86_64-linux-gnu.so",)
            def locate_file(self, item):
                return Path("/expected/package") / str(item)

        native = SimpleNamespace(__file__="/unexpected/package/pcc_step_live_research.cpython-312-x86_64-linux-gnu.so")
        with patch.object(metadata, "version", side_effect=["1.5.0", "1.5.0"]), \
             patch.object(metadata, "distribution", return_value=FakeDist()):
            with self.assertRaisesRegex(RuntimeError, "not the extension owned"):
                require_compatible_cython_wheel(native)

    def test_explicit_backend_and_isolated_instance_required(self):
        for impl in ("auto", "CUDA", None, ""):
            with self.subTest(impl=impl), self.assertRaises(ValueError):
                ObservedParticleCompetitionAndCooperation(impl=impl)
        model, _, labels = model_pair("numpy")
        model.impl = "auto"
        with self.assertRaises(ValueError):
            fit_predict_observed(model, labels)
        model.impl = "numpy"
        model._get_backend_fn = lambda: None
        with self.assertRaises(RuntimeError):
            fit_predict_observed(model, labels)
        self.assertIn("_get_backend_fn", model.__dict__)

    def test_high_level_snapshots_are_bytes_backed_and_independent(self):
        for backend in ("numpy", "numba", "cython"):
            if backend == "numba" and importlib.util.find_spec("numba") is None:
                continue
            if backend == "cython" and (
                importlib.util.find_spec("pcc_step_live_research") is None
            ):
                continue
            with self.subTest(backend=backend):
                _, observed, labels = model_pair(backend)
                report = observed.fit_predict_observed(
                    labels, max_iter=31, early_stop=False, seed=71,
                    milestones=(0, 1, 10, 31),
                )
                calculated = sum(
                    array.nbytes for snap in report.observations
                    for array in snap.arrays.values()
                )
                self.assertEqual(report.retained_bytes, calculated)
                self.assertLessEqual(calculated, 64 * 1024 * 1024)
                for snap in report.observations:
                    for array in snap.arrays.values():
                        self.assertFalse(array.flags.writeable)
                        self.assertFalse(array.flags.owndata)
                        with self.assertRaises(ValueError):
                            array.setflags(write=True)
                        base = array.base
                        while isinstance(base, np.ndarray):
                            self.assertFalse(base.flags.writeable)
                            with self.assertRaises(ValueError):
                                base.setflags(write=True)
                            base = base.base
                        self.assertIsInstance(base, bytes)
                before = tuple(
                    snap.arrays["dominance"].tobytes()
                    for snap in report.observations
                )
                observed.fit_predict(labels, max_iter=31, seed=72,
                                     early_stop=False)
                self.assertEqual(before, tuple(
                    snap.arrays["dominance"].tobytes()
                    for snap in report.observations
                ))

    def test_failure_after_fit_restores_previously_fitted_estimator(self):
        _, observed, labels = model_pair("numpy")
        observed.fit_predict(labels, max_iter=31, seed=70,
                             early_stop=False)
        original_state = observed.estimator.__dict__.copy()
        with patch(
            "pcc_observation._immutable_snapshots",
            side_effect=MemoryError("synthetic immutable copy failure"),
        ):
            with self.assertRaisesRegex(MemoryError, "synthetic"):
                observed.fit_predict_observed(
                    labels, max_iter=31, early_stop=False, seed=71,
                    milestones=(0, 1, 10, 31),
                )
        self.assertEqual(
            set(original_state), set(observed.estimator.__dict__),
        )
        for key, value in original_state.items():
            self.assertIs(value, observed.estimator.__dict__[key])
        self.assertNotIn("_get_backend_fn", observed.estimator.__dict__)

    def test_original_fit_predict_is_unmodified_after_observed_fit(self):
        base, observed, labels = model_pair("numpy")
        observed.fit_predict_observed(
            labels, max_iter=11, early_stop=False,
            milestones=(0, 1, 11), seed=71,
        )
        again = observed.fit_predict(
            labels, max_iter=11, early_stop=False, seed=72,
        )
        expected = base.fit_predict(
            labels, max_iter=11, early_stop=False, seed=72,
        )
        np.testing.assert_array_equal(again, expected)
        assert_equal_final(self, base, observed)

    @unittest.skipUnless(
        importlib.util.find_spec("pcc_step_live_research") is not None,
        "separate research Cython observer not compiled",
    )
    def test_existing_base_model_uses_canonical_cython_path(self):
        base, observed, labels = model_pair("cython")
        production_base = observed.estimator
        # This observes an EXACT base estimator, not a subclass, preserving
        # production's optimized one-hot rowmax initialization contract.
        self.assertIs(type(production_base), ParticleCompetitionAndCooperation)
        original = base.fit_predict(
            labels, max_iter=31, early_stop=True, es_chk=10, seed=71,
        )
        report = fit_predict_observed(
            production_base, labels, max_iter=31, early_stop=True,
            es_chk=10, seed=71, milestones=(0, 1, 11, 31),
        )
        np.testing.assert_array_equal(original, report.predictions)
        assert_equal_final(self, base, production_base)


if __name__ == "__main__":
    unittest.main()
