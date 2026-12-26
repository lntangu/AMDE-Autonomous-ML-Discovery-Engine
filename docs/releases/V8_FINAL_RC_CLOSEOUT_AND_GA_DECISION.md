# AMDE V8.0.0rc1 — Final RC Closeout & Independent GA Qualification Report

> **Historical Pre-Unification RC Record:** Refers to archived private repo `lntangu/amde-v8-foundation` (`22183207`). Current unified repository status is maintained in [AMDE_V8_FULL_FINAL_QUALIFICATION_REPORT.md](AMDE_V8_FULL_FINAL_QUALIFICATION_REPORT.md).

**Authoritative RC commit (immutable RC tags preserved unchanged):** `22183207b6da69b47bd3dd03ffa891f30f4e7dc9`
**Existing tags untouched:** `v8.0.0rc1`, `v8.0.0rc1-classic`, `v8.0.0rc1-aim`, `v8.0.0rc1-full`.
**GA tag created:** **NO** (per release gate discipline — no public release, no PyPI upload).

## 1. Main Commit & Post-Merge CI Closeout (`51756708977`)
- **CI URL:** https://github.com/lntangu/amde-v8-foundation/actions/runs/51756708977 (**5/5 PASS**, 0 `FutureWarning`/`DeprecationWarning`/`Node.js 20` warnings):
  - `ubuntu-latest` py3.10 / py3.12 / py3.14: `70 passed, 1 skipped` each (`3.91s` / `6.18s` / `5.93s`)
  - `macos-latest` (arm64) py3.12: `70 passed, 1 skipped` (`4.32s`)
  - `windows-latest` py3.12: `68 passed, 3 skipped` (`9.94s`)
- **Windows-specific lifecycle test confirmed executed & passed:** `tests\test_windows_process_lifecycle.py . [100%]`.
- **Skipped tests explicitly accounted:** 1 Windows-only test skipped on POSIX; 3 POSIX-only tests skipped in `test_phase_d_hardening.py` on Windows.
- **Clean venv install / lazy import / CLI smoke / uninstall:** verified across all 5 CI cells (local WSL2 lacks `python3.14-venv`/`ensurepip`).

## 2. All 25/25 Post-Merge Wheel SHA-256 Checksums
Full machine-readable table in [v8_rc1_closeout_manifest.json](../../evidence/v8_rc1_closeout_manifest.json):
- **4/4 POSIX bit-identical:** `amde_v8_foundation` `3123e122...`, `amde_v8_classic` `da1690c2...`, `amde_v8_aim` `968b00ec...`, `amde_v8_full` `7a05f3a6...`
- **3/3 Linux native bit-identical (`v7.5.1` source `37b0eb8`, dist `7.5.0a1`):** `b4956284...`
- **macOS ARM64 native:** `56e0b021...`
- **Windows AMD64 (5 wheels):** native `ab556ce8...`, foundation `f4275933...`, classic `d72dbc97...`, aim `b1644099...`, full `32e742aa...`

## 3. Memory & Resource Enforcement Audit
- `ResourceControllerV2` (`src/amde_v75/resources.py`) truthfully reports `memory_limit_enforced: false` (`MONITORED` on unprivileged Linux without writable cgroup v2; `UNSUPPORTED` on Windows/macOS).
- **Fail-closed verified live:** `ResourceProfile(require_hard_limit=True)` raises `HardMemoryEnforcementUnavailableError`.
- **Known edge case documented:** If cgroup v2 is writable with `memory.max` set higher than `requested_memory_mb`, `verify_enforcement()` currently marks `ENFORCED` against the kernel `memory.max` value.
- Thread admission (`reserve_threads`) is actively enforced in-process.

## 4. Security & Supply-Chain Closeout
- **Secret scan:** `ZERO_SECRETS_FOUND` across `src`, `tests`, `scripts`, `packaging`, `docs`, `evidence`, `.github`.
- **Unsafe call scan:** zero `pickle.load` / `eval` / `exec` / `shell=True` / `yaml.load` calls in `src/`.
- **AGKTI probes:** `10/10 PASS` (incl. `PROBE-010`/`PR-029`).
- **Signing status (truthful):** **`UNSIGNED_PRIVATE_RC_SHA256_VERIFIED_ONLY`** — no fabricated signatures generated; Sigstore/cosign or GPG ceremony required before public GA.
- **Open supply-chain gaps:** automated `pip-audit`/`cargo-audit` CVE scanning not yet wired in CI; GitHub branch protection unavailable on free private plan (`HTTP 403`).

## 5. AIM VOI Calibration & Multimodal Claim Audit
- **VOI status:** **`INSUFFICIENT_EVIDENCE_UNCALIBRATED`** (blind `AB→AC` `n=12` `CI95_hi=0.2710 >= 0.25`; combined `n=23` LODO `ECE=0.1901 > 0.12`; `n≈42` needed for `MDE=0.08`, `n≈104` for `ΔBrier=0.05`).
  - **Bounded next experiment:** Collect 19+ additional independent, license-verified non-OpenML classification clusters / field logs; lock pre-registration before running; evaluate prospective Brier CI95 & 4-bin ECE without tuning thresholds on holdout.
- **Modality capability separation:**
  - Tabular classification/regression: **end-to-end implemented & verified (CPU)**.
  - Scientific arrays: **contract + checkpointable Welford streaming CPU path**.
  - Text, image 2D, audio, video, time series, graph, 3D spatial, 4D spatiotemporal: **contract validation only; neural/forecaster/GNN backbones explicitly `DEFERRED`**.

## 6. Reproducible Kaggle Example (`examples/kaggle_tabular_example.py`)
- Offline `BSD-3-Clause` `load_breast_cancer()` (`25e2eb7b...`), `GroupShuffleSplit` (`PR-003`), train-only `StandardScaler`, shadow `RegimeAwareOptimizerRouter` receipt, validated CSV (`114` rows, `error_count=0`, `submission_sha256=5e3b1fe6...`).
- Results: `roc_auc=0.99738`, `accuracy=0.97368`, `brier=0.0167`, `193.03 ms`, peak RSS `202.48 MB`.

## 7. Independent Profile Release Decisions (Private RC vs Public GA)

| Profile | Private RC | Public GA | Key Remaining Blockers for GA |
|---|---|---|---|
| **AMDE Classic** | **`GO_WITH_LIMITATIONS`** | **`NO_GO`** | Artifact signing, automated CVE scan in CI, opt-in validation beyond shadow router, field logs |
| **AMDE AIM** | **`GO_WITH_LIMITATIONS`** | **`NO_GO`** | VOI calibration (`INSUFFICIENT_EVIDENCE_UNCALIBRATED`), uncalibrated World Model prediction, signing/CVE scan |
| **AMDE FULL** | **`GO_WITH_LIMITATIONS`** | **`NO_GO`** | All above + `VALIDATED`-only Domain Packs + deferred neural multimodal / causal / distributed pipelines |

## 8. SECS Compatibility & Recommended Final Release Action
- SECS compatibility matrix remains in [SECS_COMPATIBILITY_MAP.md](../roadmap/SECS_COMPATIBILITY_MAP.md) (verified foundations clearly separated from unbuilt SECS components).
- **Recommended action:** **HOLD all three profiles at Private Release Candidate (`v8.0.0rc1*`)** — do NOT publish publicly, do NOT upload to PyPI, and do NOT mint GA tags until the documented GA blockers are genuinely closed.
