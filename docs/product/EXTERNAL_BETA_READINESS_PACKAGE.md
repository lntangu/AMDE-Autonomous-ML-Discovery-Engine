# AMDE V8.0.1 — External Beta Readiness Package (PREPARED — NOT LAUNCHED)

> **Launch Status:** **PREPARED ONLY — DO NOT INVITE EXTERNAL TESTERS** until internal acceptance review completes and the repository owner explicitly approves launch.

## 1. Beta Tester Onboarding & System Requirements

- **Supported OS:** Linux x86_64, Windows 10/11 x86_64, macOS ARM64.
- **Python:** `3.10–3.14` (recommended: `3.12`).
- **Hardware:** CPU-only (minimum `2 vCPU`, `2 GiB RAM` recommended for tabular runs); no GPU, no CUDA, no LLM API key, and no Internet access needed at runtime after install.
- **Recommended beta profile:** `[v8-classic]` (`0` security advisories as of `2026-12-29`). Do **not** test `[v7-compat]`/`[gbdt]`/`[viz]`/`[anmc-vision]` with untrusted external model or image files while upstream `lightgbm==4.7.0` and `pillow==13.0.0` advisories remain open.

## 2. Installation Instructions (Until PyPI `8.0.1` Launches)

Install from the verified immutable GitHub Release `v8.0.1` wheel (SHA-256 `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501`):

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
WHEEL_URL="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.1/amde_automl-8.0.1-py3-none-any.whl#sha256=53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501"
python -m pip install "amde-automl[v8-classic] @ ${WHEEL_URL}"
python -m pip check && amde-v8 info --human && amde-v8 doctor
```

*(See [`docs/GETTING_STARTED_V8.md`](../GETTING_STARTED_V8.md) for Windows PowerShell commands.)*

## 3. Suggested Lightweight Evaluation Workflows

1. **CLI smoke:** `amde-v8 info`, `amde-v8 doctor`, `amde-v8 profile list`, `amde-v8 capabilities --profile classic`, `amde-v8 domain validate`, `amde-v8 anmc status`.
2. **Classification & replay:** Run `AdaptiveDiscoveryEngine` on `sklearn.datasets.load_wine()` (`time_budget_s=15.0, seed=42`), then replay with `amde-v8 replay --ws <dir> --bundle <sha256>`.
3. **Regression:** Run `AdaptiveDiscoveryEngine` on `sklearn.datasets.load_diabetes()` (`time_budget_s=15.0, seed=42`).
4. **CSV CLI:** Export a small public synthetic CSV and run `amde-v8 discover --csv ... --target ... --task classification --out ./beta_run --engine adaptive`.
5. **Clean uninstall:** `python -m pip uninstall -y amde-automl`.

## 4. Reporting Bugs, Reproduction Failures & Feedback

Use existing repository issue templates (`.github/ISSUE_TEMPLATE/`):
- **Bug report:** `bug_report.md` (include OS, Python version, `pip freeze`, exact command, traceback, seed).
- **Reproduction failure:** `reproduction_failure.md` (include workspace hash, `amde-v8 replay` output, hardware specs).
- **Algorithm correctness:** `algorithm_correctness_review.md`.
- **Statistical concern:** `statistical_concern.md`.
- **Documentation issue:** `documentation_issue.md`.

## 5. Bug Triage Severity Matrix

| Severity | Criteria | Target Response |
|---|---|---|
| **Critical (`S0`)** | Security boundary bypass, data corruption, silent wrong predictions, crash on default install/import | Pause beta expansion; immediate patch/hotfix |
| **High (`S1`)** | Replay failure, broken core CLI/API workflow, `pip check` failure on supported OS/Python | Prioritize fix in next patch release (`8.0.Z`) |
| **Medium (`S2`)** | Non-fatal UX/error-message defect, edge-case fallback mismatch, doc discrepancy | Schedule in patch or `8.1.0` |
| **Low (`S3`)** | Cosmetic formatting, minor typo, non-blocking warning | Batch in maintenance PR |
| **Enhancement** | New API, objective (`roc_auc`/`neg_log_loss`), native wheel, new modality | Track in `V8.1.0+` backlog |

## 6. Known Issues Disclosed to Beta Testers

- Pure-Python wheel (`python_fallback`; Rust `_amde_v75_core` not bundled in `v8.0.1`).
- Windows `pip 25.0.1` warns on PEP 639 metadata until upgraded.
- `amde-v8 doctor` reports `aim_ultra_ga_verified: false` outside a Git checkout (expected).
- `VOI` probabilities remain **`UNCALIBRATED`**; Track-A `rerun5` showed wall-clock drift in legacy `AMDE4Engine` (`2/5` exact, `4/5` within 1%).
- Annotated Git tag `v8.0.1` is unsigned (`5/5` release artifacts carry verified Sigstore bundles).
- Optional `[v7-compat]`/`[gbdt]`/`[viz]`/`[anmc-vision]` extras carry upstream-unfixed `lightgbm==4.7.0` / `pillow==13.0.0` advisories (`2026-12-29`).

## 7. Privacy & Data Handling Notice

- AMDE executes **100% locally** and performs zero telemetry or background uploads (`allow_auto_download=False`).
- **Do NOT upload sensitive, personal, confidential, proprietary, or clinical/medical datasets** to GitHub Issues, pull requests, or beta feedback channels. Use synthetic or public datasets (`sklearn.datasets`, anonymized CSVs) in all bug reproductions.
- **`medical_validity_status: NOT_ESTABLISHED`** — do not use AMDE outputs for clinical or medical decision-making.
