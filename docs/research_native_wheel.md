# Optional Cython research wheel — prototype only

This is a separate, experimental wheel `pypcc-live-cython-research`, not a new dependency or change to the stable `pcc_step` distribution. It contains **only** the compiled module `pcc_step_live_research`; no `pcc.py`, source `.pyx`, tests, `experiments/` code or installed production extension.

Build explicitly from the repository root:

```sh
python -m pip install "wheel" "Cython>=3.2,<4" "setuptools>=70"
python -m experiments.build_live_cython_wheel
```

Find the resulting platform/Python-specific wheel in `.cache/research_live_cython_wheel/dist/`. Inspect the wheel archive before installation (the builder does this). Install that **specific** wheel into your research virtualenv using `python -m pip install --no-deps <generated-wheel-path>`, alongside the ordinary installed PCC and its dependencies. The wheel is not automatically installed by the stable PCC package.

The builder invokes the same pinned-source Cython `generate()` transformation as [#256](https://github.com/fbreve/pypcc/pull/256): it validates production `pcc_step.pyx` against its fixed Git blob before writing generated code into private `.cache`. The function inserts bounded observation checkpoints outside the original native hotloops and rejects any drift of the original kernel. Wheel member validation rejects production files and unexpected compiled extensions. The source mapping and build flags stay research-only.

**Limitations:** This is a development-time wheel, not a signed/released distribution. Source hashes are pinned and the internal file list is checked, but neither constitutes a trusted binary signature or an independent reproducible-build guarantee. It must be rebuilt for each Python ABI/platform; CI verifies Windows/Linux on Python 3.10/3.12. Do not publish to PyPI, add it to `setup.py`, or make it a default requirement without a separate release review.

The high-level observed facade remains experimental. Its Cython path must explicitly load this module and refuse silent fallback. No UCI/P2-08 scientific fits are performed as part of packaging tests.
