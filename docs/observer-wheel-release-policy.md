# Observer wheel release policy — draft gate, not a release

This proposal is a **stacked draft on PR #304**, created to investigate distribution safely. No packages are published, no GitHub Release is created and the CI workflow uploads **metadata only**, not wheels. All production kernels and the old `fit_predict()` remain unchanged.

## Prototype audit, not official artifacts

A four-way Linux/Windows × Python 3.10/3.12 job builds the **existing** research observer from the audited #303 Git commit `b47d4491e349235f7686dabaa9e235133cd42a30`. The source transformer checks canonical Git blob `021c9a2c34f912e0d8382f05d0e21b9713ffd5fc`. The auditor checks:

- The source Git blob and core `VERSION=1.4.0` are unchanged.
- Exactly one `pcc_step_live_research` native extension is in the wheel; no `pcc_step` replacement, extra `.py`, C sources, or experimental code.
- The wheel name/version `pypcc-live-cython-research==0.0.0.dev0`, interpreter/platform tag, metadata and *all RECORD entry hashes/sizes* are internally consistent.
- SHA-256 for the whole wheel and for its extension are recorded in a machine-readable manifest, with a matching `SHA256SUMS` line.

**Metadata + hashes do not confer trust without a verified distribution channel.** The short-lived CI manifests are evidence only. The prototype is not approved or signed for distribution, and the package does not yet enforce a trusted binary digest. The existing fail-closed check in #304 binds the 1.4.0/0.0.0.dev0 *prototype* versions and the loaded module's distribution ownership.

## Official release policy for a future v1.5.0

1. Freeze the exact release-tagged PyPCC source and core version. The transformer must pin the **new** source Git blob, rather than silently reusing `1.4.0` or `0.0.0.dev0`. Revalidate exact path parity, early-stop, cached/legacy Cython and RNG evidence on the final compiled distribution.
2. Agree on an official optional observer distribution version and update the compatibility check **in the same tagged release**. Clearly state supported CPython/NumPy ABI, OS and CPU architecture; do not call the current matrix support for Python 3.13/3.14.
3. Generate Linux **manylinux** wheels using an appropriate portable build environment, run `auditwheel show/repair` as applicable, and verify import/functionality in a fresh compatible environment. Ordinary Ubuntu runner wheels tagged `linux_x86_64` are NOT portable manylinux artifacts. Build Windows native wheels with correct CPython ABI tags.
4. Review build provenance, tags, dependencies, native extension contents, RECORD metadata and SHA-256 hashes. Put reviewed wheel(s) and SHA256SUMS on an **explicitly approved, permanent GitHub Release**; avoid ephemeral Actions artifacts as a distribution method. Never publish automatically on a pull request.
5. CI must test the **exact candidate release artifacts** after installation alongside the versioned core, **outside** the source tree, with missing/wrong-wheel negative tests. Only then can public docs name an optional install procedure. PyPI publication needs separate explicit approval.

A follow-up release should not claim reproducible binaries just because Git blobs are pinned. SOURCE provenance, BINARY integrity, ABI compatibility and release approval are distinct claims.

## Release gate

**No automatic tagging, no merge, no PyPI upload and no official GitHub Release.** PR #304 remains Draft; this stacked gate is for evaluating the eventual public distribution. The 72 certified P2-08 scientific cases are out of scope and must not be repeated.
