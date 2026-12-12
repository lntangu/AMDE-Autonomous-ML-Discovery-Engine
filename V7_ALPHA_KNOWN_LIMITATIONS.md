# AMDE V7 Alpha Known Limitations

Status: **open qualification record**<br>
Version target: `7.0.0a1`

## Release blockers

- The original definitions of findings `V7-F01` through `V7-F08` were not recovered from the available branch history or reports. Their risk and disposition cannot be established by guessing.
- CI on the final pushed candidate SHA and the Linux/Windows CPython 3.10–3.14 package matrix are required. A local Windows/Python run does not establish that matrix. The Rust-only CI workflow includes macOS jobs, but V7 Alpha does not build or publish the combined Python+C99+Rust distribution for macOS; macOS is not a supported Alpha installation target.
- Clean-environment installation and verification of both the Python wheel and source distribution must pass before Alpha can qualify.
- Live PyPI API checks show `amde-automl` at 6.0.0 and `amde-v7-native` absent (HTTP 404). Register the native project and configure both OIDC Trusted Publishers before publishing. Production Pages currently serves V6.0.0; the repository has no V7 Preview deployment workflow, and production must remain unchanged until Preview is verified and explicitly approved.
- The acceptance matrix has hard gates; a numeric score cannot override an unresolved P1 or a failed hard gate.

## Runtime and native execution

- **Windows LightGBM/OpenMP order:** import AMDE before scikit-learn loads its bundled `vcomp140.dll` if LightGBM candidate evaluation is needed. If that DLL is already visible when AMDE first checks the process, the LightGBM path is rejected with an `EvaluationError` rather than entering an unverified native call. Restart the process and import AMDE first. This guard was exercised on local Windows Python 3.14; the declared cross-platform CI matrix remains unqualified for the current candidate.
- `AcrDecision.memory_limit_mb` is advisory. ACR does not monitor or enforce a process memory cap.
- The Rust/PyO3 extension is built and distributed separately from `amde-automl`. The Python fallback remains available but has different performance characteristics.
- The C99 CPython buffer extension and ABI-independent C99 core depend on a suitable local compiler. Their availability is build-dependent.
- The optional `wgpu` GPU route is device- and driver-dependent. CUDA is not used. GPU support is not a universal performance or compatibility claim.
- AlgIR currently models optimizer state and 1D vector workloads. It does not establish general N-dimensional tensor semantics, spatial operators, or arbitrary WGSL shader compilation.

## ML and compatibility

- Metadata declares scikit-learn `>=1.3`; the local qualification environment uses scikit-learn 1.9.1. The declared dependency interval has not been tested as a full compatibility matrix.
- Classification, regression, preprocessing, serialization, and holdout behavior need clean-wheel and supported-version checks in addition to focused source-tree regressions.
- Optional model families and benchmark dependencies can alter installed behavior; only the tested extras and exact versions in the qualification report have evidence.

## Evidence and science

- The Adult notebook is a single-seed demonstration, not comparative benchmark evidence. No superiority or universal speed claim is supported.
- Existing historical benchmark reports describe earlier commits and protocols; they do not prove the current candidate's behavior.
- Provenance and manifest code has targeted evidence, but installed-wheel, non-Git archive, interrupted-run, and repeated full-suite immutability modes require broader verification.
- The full `V6-F01`–`V6-F12` dispositions are recorded in the defect ledger with remaining open checks. They are not all closed merely because selected regression tests pass.

## User impact

Until every gate in [V7_ALPHA_ACCEPTANCE_MATRIX.md](V7_ALPHA_ACCEPTANCE_MATRIX.md) passes, install this version only for evaluation and do not treat it as a qualified Alpha release.
