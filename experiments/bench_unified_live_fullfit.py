"""Paired synthetic full-fit CPU benchmark for the unified low-level observer.

No official datasets, no P2-08 cases, no scientific metrics. The same
instance-local dispatch wrapper is used in both arms to avoid measuring a
different Python post-processing path, especially for Numba. This is a
research integration benchmark, NOT installed-package default-mode timing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import struct
import subprocess
import sys
import time

import numpy as np
from pcc import ParticleCompetitionAndCooperation
from experiments.live_milestones import observe_sequential


def fixture(nodes=500, per_class=12):
    if type(nodes) is not int or not 48 <= nodes <= 1500:
        raise ValueError("nodes must be in 48..1500")
    if type(per_class) is not int or not 3 <= per_class <= nodes // 4:
        raise ValueError("invalid labeled nodes per class")
    neighbors = np.full((nodes, 16), -1, dtype=np.int64)
    for i in range(nodes):
        neighbors[i, :10] = [(i + j) % nodes for j in
                             (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)]
    degrees = np.full(nodes, 10, dtype=np.int64)
    labels = np.full(nodes, -1, dtype=np.int64)
    home = 2 * np.arange(per_class)
    labels[home] = 0
    labels[nodes // 2 + home] = 1
    return neighbors, degrees, labels


def state_digest(model):
    h = hashlib.sha256()
    for array in (model.node.dominance, model.node.label,
                  model.part.homenode, model.part.curnode, model.part.label,
                  model.part.strength, model.part.dist_table, model.owndeg):
        data = np.ascontiguousarray(array)
        h.update(str(data.shape).encode("ascii"))
        h.update(data.dtype.str.encode("ascii"))
        h.update(data.tobytes())
    return h.hexdigest()


def numpy_rng_digest():
    state = np.random.get_state()
    h = hashlib.sha256()
    h.update(state[0].encode("ascii"))
    h.update(state[1].astype("<u4", copy=False).tobytes())
    h.update(repr(state[2:]).encode("ascii"))
    return h.hexdigest()


def next_numba_random_bits():
    # Imported lazily: optional Numba remains optional for non-Numba use.
    from numba import njit
    if not hasattr(next_numba_random_bits, "_next"):
        @njit
        def _next():
            return np.random.random()
        next_numba_random_bits._next = _next
    return struct.pack("<d", next_numba_random_bits._next()).hex()


def production_backend(backend):
    if backend == "numpy":
        from pcc_numpy import pcc_propagate_numpy
        return pcc_propagate_numpy
    if backend == "numba":
        from pcc_numba import pcc_propagate_numba
        return pcc_propagate_numba
    if backend == "cython":
        from pcc_step import pcc_propagate
        return pcc_propagate
    raise ValueError("backend must be numpy, numba or cython")


def prepare(graph, degrees, labels, backend, mode, milestones, observed):
    # Selecting the exact implementation here bypasses pcc.py fallback.
    fn = production_backend(backend)
    model = ParticleCompetitionAndCooperation(impl=backend)
    model.set_graph(graph, degrees, k_nn=10)
    reports = []
    use_cache = mode == "early-cached"

    def dispatch(*args, **kwargs):
        if backend == "cython":
            kwargs["experimental_rowmax_cache"] = use_cache
            kwargs["experimental_canonical_rowmax_init"] = use_cache
        if not observed:
            return fn(*args, **kwargs)
        trace = observe_sequential(
            backend, *args, milestones=milestones, **kwargs,
        )
        reports.append(trace)
        return None

    # Research-only instance injection. No global monkeypatch or code edits.
    # Both arms use the identical dispatch wrapper and post-processing branch.
    model._get_backend_fn = lambda: dispatch
    return model, labels.copy(), reports


def run_batch(graph, degree, labels, *, backend, mode, iterations,
              milestones, fits, observed):
    prepared = [
        prepare(graph, degree, labels, backend, mode, milestones, observed)
        for _ in range(fits)
    ]
    tic = time.process_time_ns()
    predictions = [
        model.fit_predict(
            known, max_iter=iterations, early_stop=mode != "no-stop",
            seed=71,
        )
        for model, known, _ in prepared
    ]
    cpu_ns = time.process_time_ns() - tic
    # Verify outside the timed region; no extra propagation.
    results = []
    snapshot_bytes = 0
    effective_iterations = None
    for (model, _, captures), pred in zip(prepared, predictions):
        pred_hash = hashlib.sha256(
            np.asarray(pred, dtype="<i8").tobytes(),
        ).hexdigest()
        results.append((pred_hash, state_digest(model)))
        if observed:
            if len(captures) != 1 or not captures[0].observed_iterations:
                raise AssertionError("missing observed propagation")
            trace = captures[0]
            if trace.observed_iterations[0] != 0:
                raise AssertionError("missing initial observation")
            if trace.observed_iterations != tuple(
                x for x in milestones if x <= trace.info["effective_iterations"]
            ):
                raise AssertionError("incorrect observed checkpoint schedule")
            if effective_iterations is None:
                effective_iterations = trace.info["effective_iterations"]
            elif effective_iterations != trace.info["effective_iterations"]:
                raise AssertionError("inconsistent stopping across seeded fits")
            snapshot_bytes += trace.bytes_copied
    if len(set(results)) != 1:
        raise AssertionError("non-reproducible seeded fits within batch")

    rng = None
    if backend == "numpy":
        rng = numpy_rng_digest()
    elif backend == "numba":
        rng = next_numba_random_bits()
    return {
        "cpu_ns": cpu_ns,
        "prediction_sha256": results[0][0],
        "full_state_sha256": results[0][1],
        "next_rng_fingerprint": rng,
        "fits": fits,
        "snapshot_bytes": snapshot_bytes,
        "effective_iterations_if_observed": effective_iterations,
    }


def benchmark(backend, mode="no-stop", *, nodes=500, iterations=5000,
              repeats=3, fits=120):
    if backend not in ("numpy", "numba", "cython"):
        raise ValueError("explicit backend is required")
    if mode not in ("no-stop", "early-cached", "early-legacy"):
        raise ValueError("unknown Cython observation mode")
    if backend != "cython" and mode != "no-stop":
        raise ValueError("NumPy/Numba benchmark requires no-stop mode")
    if type(iterations) is not int or not 100 <= iterations <= 10000:
        raise ValueError("invalid iterations")
    if type(repeats) is not int or not 2 <= repeats <= 5:
        raise ValueError("invalid repeats")
    if type(fits) is not int or not 1 <= fits <= 200:
        raise ValueError("invalid fits")
    graph, degree, labels = fixture(nodes)
    milestones = tuple(i for i in (0, 1, 10, 50, 100, 250, 500, iterations)
                       if i <= iterations)
    # Exclude compiler/JIT warmups from medians. Both arms invoke a complete fit.
    warm_a = run_batch(
        graph, degree, labels, backend=backend, mode=mode,
        iterations=iterations, milestones=milestones, fits=1,
        observed=False,
    )
    warm_b = run_batch(
        graph, degree, labels, backend=backend, mode=mode,
        iterations=iterations, milestones=milestones, fits=1,
        observed=True,
    )
    keys = ("prediction_sha256", "full_state_sha256", "next_rng_fingerprint")
    for key in keys:
        if warm_a[key] != warm_b[key]:
            raise AssertionError("warmup baseline/observed mismatch: " + key)

    pairs = []
    for rep in range(repeats):
        order = (False, True) if rep % 2 == 0 else (True, False)
        pair = {}
        for observed in order:
            label = "observed" if observed else "baseline"
            pair[label] = run_batch(
                graph, degree, labels, backend=backend, mode=mode,
                iterations=iterations, milestones=milestones, fits=fits,
                observed=observed,
            )
        for key in keys:
            if pair["baseline"][key] != pair["observed"][key]:
                raise AssertionError(f"pair {rep}: divergent {key}")
        pairs.append({
            "order": ["observed" if x else "baseline" for x in order],
            "baseline_cpu_ns": pair["baseline"]["cpu_ns"],
            "observed_cpu_ns": pair["observed"]["cpu_ns"],
            "snapshot_bytes": pair["observed"]["snapshot_bytes"],
            "pred_sha256": pair["observed"]["prediction_sha256"],
            "state_sha256": pair["observed"]["full_state_sha256"],
        })
    aa = [p["baseline_cpu_ns"] for p in pairs]
    bb = [p["observed_cpu_ns"] for p in pairs]
    if min(aa + bb) <= 0:
        raise AssertionError("insufficient CPU clock resolution")
    ratios = [b / a for a, b in zip(aa, bb)]
    meda = statistics.median(aa)
    medb = statistics.median(bb)
    return {
        "schema": "pypcc-unified-synthetic-full-fit-cpu/v1",
        "head_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip(),
        "backend": backend, "mode": mode, "os": platform.platform(),
        "python": sys.version.split()[0], "numpy": np.__version__,
        "nodes": nodes, "particles": 24, "active_degree": 10,
        "dense_neighbor_width": 16, "iterations": iterations,
        "early_stop": mode != "no-stop", "seed": 71,
        "milestones": milestones, "repeats": repeats, "fits_per_batch": fits,
        "pairs": pairs,
        "median_baseline_cpu_ms_fit": meda / (1e6 * fits),
        "median_observed_cpu_ms_fit": medb / (1e6 * fits),
        "ratio_of_medians": medb / meda,
        "median_paired_overhead_pct": 100.0 * (statistics.median(ratios) - 1.0),
        "paired_overhead_pct": [100.0 * (x - 1) for x in ratios],
        "snapshot_bytes_per_fit": warm_b["snapshot_bytes"],
        "warmups_excluded": True,
        "state_and_rng_fingerprints_within_backend_equal": True,
        "limitations": [
            "Synthetic fixed graph/labels only; not P2-08 data or general performance",
            "Both arms use an instance-local research dispatch wrapper, not default pcc.py dispatch",
            "Complete fit_predict timed, but graph setup, post-timing hashes and export excluded",
            "Native Cython baseline RNG state is not directly exportable; full state and predictions compared",
            "OS process CPU timing can be noisy/quantized, especially on Windows",
            "No peak-RSS or disk export measurements; snapshots held in memory",
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=("numpy", "numba", "cython"))
    ap.add_argument("--mode", default="no-stop",
                    choices=("no-stop", "early-cached", "early-legacy"))
    ap.add_argument("--nodes", type=int, default=500)
    ap.add_argument("--iterations", type=int, default=5000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--fits", type=int, default=120)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    report = benchmark(
        a.backend, a.mode, nodes=a.nodes, iterations=a.iterations,
        repeats=a.repeats, fits=a.fits,
    )
    rendered = json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    print("BENCH_RESULT " + rendered.rstrip())


if __name__ == "__main__":
    main()
