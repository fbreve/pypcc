**Historical staging record (PR #305).** The current integrated RC1 branch uses `1.5.0rc1` for both distributions and uploads metadata only; the 1.4.0-dev1 instructions below describe the superseded standalone staging workflow. See `docs/v1.5.0-rc1-validation.md`.

---

# Optional Cython wheel — release staging prototype

**This work does not publish or install a public distribution.** It is a focused build-only candidate, independent of the optional observation API in [PR #304](https://github.com/fbreve/pypcc/pull/304). The result is two platform-specific wheels per runner (CPython 3.10 and 3.12) and a SHA-256 manifest. All assets remain short-lived **CI artifacts** until a maintainer separately approves a release.

## Provenance and scope

- The generator `tools/build_live_cython.py` is preserved by **exact Git blob** from the audited [research PR #303](https://github.com/fbreve/pypcc/pull/303). It checks the canonical source blob `021c9a2c34f912e0d8382f05d0e21b9713ffd5fc` before inserting checkpoint instrumentation, rejects ambiguous anchors, and verifies original compiled particle hotloops are unchanged.
- Source: `pcc_step.pyx` on current `master`, with that same canonical blob.
- Core distribution: `pcc_step==1.4.0`, unchanged. **Staging-only wheel distribution**: `pypcc-live-cython==1.4.0.dev1` (not installable by existing #304 compatibility check; not an official binary). The dev suffix prevents accidental representation as an official stable wheel. Any future v1.5.0 must be re-audited against its release source and assigned a new matching distribution version.
- No edits to PCC kernels, production `setup.py`, `VERSION`, default dependencies or RNG.

## Build flow

The dedicated workflow `release-cython-wheel-stage.yml` runs on Linux x86_64 and Windows AMD64. It stages the generated native source with `python tools/release_cython/prepare.py`, then uses `cibuildwheel` to build CPython 3.10 and 3.12 ABI-specific wheels. Linux wheels must receive a **manylinux** platform tag (not a generic `linux_x86_64` tag); Windows wheels must have `win_amd64`. The wheel smoke check imports the compiled module without running a PCC fit.

Run `python tools/release_cython/audit.py wheelhouse` to inspect the wheel archives and write `SHA256SUMS.txt` + `artifact-manifest.json`. The audit rejects extra modules, production files, unexpected Python tags, missing RECORD metadata and non-manylinux Linux wheels. It does **not** cryptographically sign or prove the build reproducible.

## Release gate remaining

1. Review and formally choose future `pcc_step` and `pypcc-live-cython` versions; do not publish `1.4.0.dev1`.
2. Revise PR #304's prototype Cython compatibility guard to accept the reviewed *official* pair, with source fingerprint/metadata/installed binary checks; this staging branch intentionally does not change API behavior.
3. Install the final wheels alongside the candidate public API **outside checkout**, test predictions/full state, stopping, snapshots and appropriate RNG continuity across supported platforms; GitHub-installed research wheel tests in #304 do not certify this new wheel.
4. Review manylinux audit reports, compiler/NumPy ABI compatibility, wheel manifest SHA-256 and the eventual GitHub Release page. Only then decide publication and a v1.5.0 release.

No scientific P1/P2-08 data are loaded or trained by staging.
