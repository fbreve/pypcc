**Historical staging record (PR #308).** The integrated unpublished `1.5.0rc1` candidate supersedes its `1.4.0/1.4.0.dev1` setup; see `docs/v1.5.0-rc1-validation.md`. The historical evidence below describes the earlier PR and must not be used as installation guidance for RC1.

---

# Consolidating optional Cython observation distribution — staging proposal

This integration draft is stacked on [#304](https://github.com/fbreve/pypcc/pull/304), and consumes the **exact** staged builder commit `4886e9abff9ea5fa4f9c9c50662543e176dea5a2` from [#305](https://github.com/fbreve/pypcc/pull/305). The former `pypcc-live-cython-research==0.0.0.dev0` is no longer accepted in this candidate; the **single staging distribution** is `pypcc-live-cython==1.4.0.dev1`. Its native import remains `pcc_step_live_research` (no algorithm or ABI changes).

**This is not a public release.** The official v1.5.0 distribution is a future decision. In particular, when the core version changes to `pcc_step==1.5.0`, the native source Git blob, observer build metadata, and both sides of the compatibility pair must be reviewed and updated together. Never reuse the `1.4.0 / 1.4.0.dev1` staging gate.

The CI builds cp310/cp312 Linux x86_64 via cibuildwheel (manylinux tag mandatory) and Windows amd64. For every OS/ABI it installs the candidate `pcc_step` and the exact wheel from #305's builder in the *same* environment, tests end-to-end **from outside both source checkouts** with an intentionally synthetic graph, and checks native and observed states and immutable snapshots. It rejects wrong versions, untracked binaries, and silent backend fallback. The staging verifier checks the original `pcc_step.pyx` source blob, wheel METADATA/WHEEL, RECORD SHA-256 and member sizes, and generates a manifest + SHA256SUMS. The workflow uploads only metadata, not binaries.

**Limits:** SHA256 and RECORD are integrity checks, not signing or reproducible-build proof. The staged wheel is an unsigned pre-release. Do not infer macOS, ARM, musl, Python 3.11/3.13 or all NumPy ABI combinations. No P1/P2-08 scientific fits. No merge, PyPI upload, GitHub Release, version tag or `master` mutation.
