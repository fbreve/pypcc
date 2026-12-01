"""Measure actual production fit_predict versus the new observed facade.

Paired synthetic COMPLETE fit timings. No override of _get_backend_fn on the
production baseline; no real P1/P2-08 datasets, no extra science. No benchmark
work occurs on module import.
"""
import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
from pcc import ParticleCompetitionAndCooperation
from experiments.observed_estimator import ObservedParticleCompetitionAndCooperation
from experiments.bench_unified_live_fullfit import (
    fixture, state_digest, numpy_rng_digest, next_numba_random_bits,
    production_backend,
)


def _check_options(backend, mode, nodes, iterations, fits, repeats):
    if backend not in ("numpy", "numba", "cython"):
        raise ValueError("backend must be explicit")
    if mode not in ("no-stop", "early-cached"):
        raise ValueError("unsupported mode")
    if mode == "early-cached" and backend != "cython":
        raise ValueError("early-cached is Cython only")
    if type(nodes) is not int or not 48 <= nodes <= 1500:
        raise ValueError("nodes outside 48..1500")
    if type(iterations) is not int or not 100 <= iterations <= 10000:
        raise ValueError("iterations outside 100..10000")
    if type(fits) is not int or not 1 <= fits <= 150:
        raise ValueError("fits outside 1..150")
    if type(repeats) is not int or not 2 <= repeats <= 5:
        raise ValueError("repeats outside 2..5")


def _prepare(graph, degree, labels, backend, observed):
    if observed:
        model = ObservedParticleCompetitionAndCooperation(impl=backend)
    else:
        model = ParticleCompetitionAndCooperation(impl=backend)
        # Fail closed if the regular estimator resolved another backend.
        if model._get_backend_fn() is not production_backend(backend):
            raise RuntimeError("default estimator unexpectedly selected fallback")
    model.set_graph(graph, degree, k_nn=10)
    return model, labels.copy()


def _run_batch(graph, degree, labels, backend, mode, iterations,
               milestones, fits, observed):
    models = [
        _prepare(graph, degree, labels, backend, observed)
        for _ in range(fits)
    ]
    fit_params = {
        "max_iter": iterations,
        "early_stop": mode == "early-cached",
        "seed": 71,
    }
    start = time.process_time_ns()
    outputs = []
    for model, known in models:
        if observed:
            outputs.append(model.fit_predict_observed(
                known, milestones=milestones, **fit_params,
            ))
        else:
            outputs.append(model.fit_predict(known, **fit_params))
    cpu_ns = time.process_time_ns() - start

    predictions = []
    states = []
    total_snapshot_bytes = 0
    obs_count = None
    reached_iters = None
    for (model, _), value in zip(models, outputs):
        if observed:
            if not value.observations or value.observed_iterations[0] != 0:
                raise AssertionError("observed fit lacks initial capture")
            expected = tuple(
                x for x in milestones if x <= value.info["effective_iterations"]
            )
            if value.observed_iterations != expected:
                raise AssertionError("wrong observed schedule")
            if value.backend != backend:
                raise AssertionError("wrong observed backend")
            if "_get_backend_fn" in model.estimator.__dict__:
                raise AssertionError("instance dispatch was not restored")
            if obs_count is None:
                obs_count = len(value.observations)
                reached_iters = value.info["effective_iterations"]
            elif len(value.observations) != obs_count:
                raise AssertionError("observations disagree across seeded fits")
            total_snapshot_bytes += value.bytes_copied
            pred = value.predictions
            base_model = model.estimator
        else:
            pred = value
            base_model = model
        predictions.append(
            np.asarray(pred, dtype="<i8").tobytes()
        )
        states.append(state_digest(base_model))
    if len(set(predictions)) != 1 or len(set(states)) != 1:
        raise AssertionError("identically seeded fits diverged within batch")
    import hashlib
    rng = None
    if backend == "numpy":
        rng = numpy_rng_digest()
    elif backend == "numba":
        rng = next_numba_random_bits()
    return {
        "cpu_ns": cpu_ns,
        "prediction_sha256": hashlib.sha256(predictions[0]).hexdigest(),
        "state_sha256": states[0],
        "rng_after_fingerprint": rng,
        "snapshot_bytes": total_snapshot_bytes,
        "observed_count": obs_count,
        "reached_iterations": reached_iters,
        "fits": fits,
    }


def benchmark(*, backend, mode="no-stop", nodes=500, iterations=5000,
              fits=75, repeats=3):
    _check_options(backend, mode, nodes, iterations, fits, repeats)
    graph, degree, labels = fixture(nodes)
    milestones = tuple(sorted(set(
        v for v in (0, 1, 10, 100, 500, iterations) if v <= iterations
    )))
    # Both arms warm up the *actual intended dispatch* outside CPU sampling.
    warm_default = _run_batch(
        graph, degree, labels, backend, mode, iterations,
        milestones, 1, False,
    )
    warm_observed = _run_batch(
        graph, degree, labels, backend, mode, iterations,
        milestones, 1, True,
    )
    equal = ("prediction_sha256", "state_sha256", "rng_after_fingerprint")
    for key in equal:
        if warm_default[key] != warm_observed[key]:
            raise AssertionError(f"warmup default/facade mismatch: {key}")
    pairs = []
    for repetition in range(repeats):
        order = (False, True) if repetition % 2 == 0 else (True, False)
        outcomes = {}
        for observed in order:
            label = "facade" if observed else "default"
            outcomes[label] = _run_batch(
                graph, degree, labels, backend, mode, iterations,
                milestones, fits, observed,
            )
        for key in equal:
            if outcomes["default"][key] != outcomes["facade"][key]:
                raise AssertionError(f"pair {repetition} mismatch: {key}")
        pairs.append({
            "order": ["facade" if x else "default" for x in order],
            "default_cpu_ns": outcomes["default"]["cpu_ns"],
            "facade_cpu_ns": outcomes["facade"]["cpu_ns"],
            "snapshot_bytes_total": outcomes["facade"]["snapshot_bytes"],
            "observed_count": outcomes["facade"]["observed_count"],
            "effective_iterations": outcomes["facade"]["reached_iterations"],
            "prediction_sha256": outcomes["facade"]["prediction_sha256"],
            "full_state_sha256": outcomes["facade"]["state_sha256"],
        })
    base = [row["default_cpu_ns"] for row in pairs]
    obs = [row["facade_cpu_ns"] for row in pairs]
    if min(base + obs) <= 0:
        raise AssertionError("CPU resolution insufficient")
    ratios = [b / a for a, b in zip(base, obs)]
    medbase = statistics.median(base)
    medobs = statistics.median(obs)
    return {
        "schema": "pypcc-observed-facade-vs-default-cpu/v1",
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "numpy": np.__version__,
        "backend": backend,
        "mode": mode,
        "graph": "synthetic 500-node ring with 10 active and 16 padded neighbors",
        "nodes": nodes,
        "iterations_limit": iterations,
        "seed": 71,
        "milestones": list(milestones),
        "fits_per_sample": fits,
        "paired_repeats": repeats,
        "pairs": pairs,
        "default_cpu_ms_per_fit": medbase / (1e6 * fits),
        "observed_cpu_ms_per_fit": medobs / (1e6 * fits),
        "ratio_of_medians": medobs / medbase,
        "median_paired_overhead_percent": 100 * (statistics.median(ratios) - 1),
        "per_pair_overhead_percent": [100 * (r - 1) for r in ratios],
        "planned_snapshot_bytes_per_fit": warm_observed["snapshot_bytes"],
        "seeded_prediction_and_final_state_parity": True,
        "numba_numpy_post_fit_rng_parity_if_applicable": True,
        "warmups_excluded": True,
        "limitations": [
            "Synthetic data only: not a real-world scientific performance estimate",
            "Default baseline is unmodified pcc.py dispatch, no monkeypatch",
            "Snapshot output and facade allocs included; graph construction excluded",
            "No disk I/O, build time, peak RSS or garbage collector isolation",
            "Shared CI OS CPU quantization and runtime noise; 3 pairs per mode",
            "Cython original xorshift state not exported by baseline",
            "Different backend modes use different internal paths and may stop early",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True,
                        choices=("numpy", "numba", "cython"))
    parser.add_argument("--mode", default="no-stop",
                        choices=("no-stop", "early-cached"))
    parser.add_argument("--nodes", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--fits", type=int, default=75)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = benchmark(
        backend=args.backend, mode=args.mode, nodes=args.nodes,
        iterations=args.iterations, fits=args.fits, repeats=args.repeats,
    )
    txt = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")
    print("FACADE_BENCH_RESULT " + txt.rstrip())


if __name__ == "__main__":
    main()
