"""Smoke-test installed public API and optional compiled Cython from OUTSIDE checkout.

The source-tree runner invokes a new Python process in an empty temporary
directory. All imports must therefore resolve to installed distributions.
No official UCI data, no private P2-08 snapshots or grants.
"""
import subprocess
import sys
import tempfile

SCRIPT = r'''
from pathlib import Path
import numpy as np
from pcc import ParticleCompetitionAndCooperation
from pcc_observation import fit_predict_observed
import pcc_step
import pcc_step_live_research

assert Path(pcc_step.__file__).resolve() != Path(pcc_step_live_research.__file__).resolve()
n = 12
neighbors = np.full((n, 3), -1, dtype=np.int64)
for i in range(n):
    neighbors[i, :2] = [(i-1) % n, (i+1) % n]
degrees = np.full(n, 2, dtype=np.int64)
labels = np.full(n, -1, dtype=np.int64)
labels[[0, 6]] = [3, 9]
plain = ParticleCompetitionAndCooperation(impl="cython")
observed = ParticleCompetitionAndCooperation(impl="cython")
plain.set_graph(neighbors, degrees, k_nn=2)
observed.set_graph(neighbors, degrees, k_nn=2)
normal = plain.fit_predict(labels, seed=71, max_iter=31,
                           early_stop=True, es_chk=10)
result = fit_predict_observed(
    observed, labels, seed=71, max_iter=31,
    early_stop=True, es_chk=10, milestones=(0, 1, 10, 31),
)
np.testing.assert_array_equal(normal, result.predictions)
np.testing.assert_array_equal(plain.node.dominance, observed.node.dominance)
np.testing.assert_array_equal(plain.node.label, observed.node.label)
np.testing.assert_array_equal(plain.owndeg, observed.owndeg)
for field in ("curnode", "strength", "dist_table"):
    np.testing.assert_array_equal(
        getattr(plain.part, field), getattr(observed.part, field),
    )
assert result.backend == "cython"
assert result.observations
assert result.retained_bytes > 0
assert result.retained_bytes <= 64 * 1024 * 1024
for sample in result.observations:
    for array in sample.arrays.values():
        assert not array.flags.writeable
        try:
            array.setflags(write=True)
        except ValueError:
            pass
        else:
            raise AssertionError("Installed public snapshot was made mutable")
        base = array.base
        while isinstance(base, np.ndarray):
            assert not base.flags.writeable
            base = base.base
        assert isinstance(base, bytes), type(base)
assert "_get_backend_fn" not in observed.__dict__
print("INSTALLED_PUBLIC_CYTHON_OBSERVATION_PASS")
'''

def main():
    with tempfile.TemporaryDirectory(prefix="pcc-installed-observer-") as out:
        subprocess.run([sys.executable, "-c", SCRIPT], cwd=out, check=True)

if __name__ == "__main__":
    main()
