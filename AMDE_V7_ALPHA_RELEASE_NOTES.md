# AMDE V7 Alpha Release Notes

Version: `7.0.0a1`<br>
Status: **pre-release candidate work; not published or qualified**

## Scope

AMDE V7 Alpha is the first pre-release line for the V7 Python, Rust/PyO3, and portable C99 components. It retains the existing V6 discovery and estimator APIs while adding typed AlgIR execution, bounded E-Graph canonicalization, and CPU-first ACR dispatch. The distribution version is `7.0.0a1`; the Rust workspace crate version `0.7.0-dev` is an internal crate version, not the Python distribution version.

## Work included in this candidate

- Restored estimator fit finalization and legacy constructor aliases, instantiated multi-fidelity MLP evaluators, and made tabular transforms reject unexpected columns.
- Added recursive Rust AlgIR arity/type/shape validation, malformed bytecode rejection, task-step bounds, and bounded raw E-Graph JSON inputs.
- Removed floating-point E-Graph rewrites that could alter grouping, clipping, signed zero, infinities, or NaNs. Constant identity preserves exact f64 values and distinguishes `+0.0` from `-0.0`.
- Documented ACR `memory_limit_mb` as advisory because dispatch does not enforce a memory cap.
- Fixed selected convergence and statistical edge cases, explicit missing-root provenance classification, and notebook train-only preprocessing and output isolation.

## Compatibility and installation

Python metadata declares `>=3.10,<3.15`. The package and release matrix targets Linux x86_64 and Windows AMD64 on Python 3.10 through 3.14. A separate Rust CI workflow also runs macOS jobs, but the combined Python+C99+Rust distribution is not built or released for macOS, so macOS is not a supported Alpha installation target. The declaration and CI matrix do not establish that every target is qualified; see [V7 Alpha Known Limitations](V7_ALPHA_KNOWN_LIMITATIONS.md) and the [qualification report](V7_ALPHA_QUALIFICATION_REPORT.md).

The Python distribution and the PyO3 native extension are built as separate artifacts. The portable C99 components are built opportunistically when a compatible compiler is available. No package has been published from this work.

## Verification status

This document describes the candidate contents, not a release approval. The exact current SHA test, platform matrix, clean wheel and sdist installation, manifest, and evidence results are in the [qualification report](V7_ALPHA_QUALIFICATION_REPORT.md). The final verdict remains **NO-GO** until all hard gates pass.

## Scientific claims

No comparative accuracy, universal speedup, state-of-the-art, or scientific superiority claim is made. A notebook demo is a usability example, not a benchmark result.
