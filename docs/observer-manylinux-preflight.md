# Manylinux_2_28 x86_64 observer prototype preflight

**Draft and unpublished.** This stacked PR depends on #306 (which depends on #304). It changes only the research preflight and CI; no production `pcc.py`, `pcc_step.pyx`, `fit_predict()`, native kernels or packaging defaults are modified.

The GitHub Actions matrix builds `cp310-cp310` and `cp312-cp312` wheels within a dated PyPA image `quay.io/pypa/manylinux_2_28_x86_64:2026.05.07-2` on x86_64. The exact original source and source-to-source generator come from audited research commit `b47d4491e349235f7686dabaa9e235133cd42a30`; the generator refuses any change from its pinned original `pcc_step.pyx` Git blob. The image's resolved digest is logged in CI evidence.

Inside that image the builder compiles the **separate** `pcc_step_live_research` native extension and runs `auditwheel show`, `auditwheel repair --plat manylinux_2_28_x86_64`, then `auditwheel show` again. The auditor from #306 checks the canonical source pin, version, one-extension archive policy, complete RECORD hashes/sizes, expected CPython ABI and **explicit** `manylinux_2_28_x86_64` tag. It emits a wheel SHA-256 and metadata manifest with `release_approved: false`.

After repairing, a new host-side virtual environment installs the *unmodified* candidate public package non-editably and the newly repaired wheel, runs the installed synthetic Cython observed-vs-production parity test **outside** the source checkouts, and checks that version-gated imports resolve. This is a pilot for Linux x86_64 + glibc 2.28 or later; it does **not** claim support for aarch64, Alpine/musl, macOS, Python 3.11/3.13, or every NumPy version.

All resulting wheels remain temporary inside the CI runner and **must never be uploaded**. The only uploaded artifacts are `manifest.json`, `SHA256SUMS`, auditwheel logs and Docker image digest metadata (7-day retention). These are evidence, not a signed trusted distribution.

**Do not publish or merge merely because these tests pass.** The version pair `pcc_step 1.4.0` / `pypcc-live-cython-research 0.0.0.dev0` is explicitly the frozen prototype, NOT v1.5.0 release metadata. Official distribution still requires a tagged-version pair, a review of the supply chain and compiler, final release artifacts, a durable hash manifest, and explicit approval. No P2-08 scientific experiment is executed.
