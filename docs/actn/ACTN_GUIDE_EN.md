# ACTN — AMDE Community Testing Network (English Guide)

## 1. What ACTN Is

ACTN (`amde_actn`) is a lightweight, local-first, offline-capable community testing and benchmarking runner for AMDE. It lets testers run Quick Tests and standardized synthetic benchmark suites, catch compatibility/installation defects, inspect actionable sanitized failure reports, and optionally export sanitized JSON evidence for maintainer review.

## 2. What ACTN Is Not

ACTN is **not** a foundation-model platform, dataset marketplace, dataset donation program, distributed GPU compute network, persistent volunteer worker daemon, public tester leaderboard, or automatic issue-filing bot. No remote coordinator backend is deployed in this phase.

## 3. Installation

ACTN adds **zero mandatory dependencies** to AMDE Core (`dependencies = []`). AMDE Core keeps working unchanged if ACTN is absent, disabled, or offline.

```bash
# Editable / source checkout
python -m pip install -e ".[v8-classic,actn]"

# Stdlib-only runner (compatibility/report tools without ML tasks)
python -m pip install -e ".[actn]"
```

Console script: `amde-actn` (or `python -m amde_actn`). No root/admin rights, no account, no GPU, and no background service are required.

## 4. Quick Test

```bash
amde-actn quick-test --output actn_quick.json
```

Runs 8 lightweight offline checks (Python range, lazy heavy-ML import check, `python -m amde_v8 info`/`doctor`, invalid-input rejection, synthetic binary/multiclass/regression checks, and same-seed determinism check) with zero dataset downloads and zero neural networks. Typical duration is well under two minutes on a standard CPU (actual time depends on hardware).

## 5. ACTN Synthetic Benchmark Suites

```bash
amde-actn benchmark list
amde-actn benchmark run binary_classification --output actn_bin.json
amde-actn benchmark run multiclass_classification --output actn_multi.json
amde-actn benchmark run regression --output actn_reg.json
amde-actn benchmark run compatibility --output actn_compat.json
amde-actn benchmark run runtime_memory --output actn_rt.json
amde-actn benchmark run reproducibility --output actn_repro.json
```

All suites (`benchmark_suite_version = "1.0.0"`) are **ACTN synthetic benchmark suites** (not external standardized leaderboards such as AMLB/TabArena). They use deterministic in-memory synthetic datasets (`CC0-1.0`) and strictly separate correctness, predictive quality, runtime, memory, and reproducibility. Pass `--task <task_id>` to run an allowlisted subset.

## 6. Report Inspection & Maintainer Tools

```bash
amde-actn report inspect actn_quick.json
amde-actn report validate actn_quick.json
amde-actn report summarize ./reports/
amde-actn report compare run_a.json run_b.json
amde-actn report export-repro actn_quick.json --output repro.json
amde-actn report verify-rerun actn_quick.json --output verify.json
```

- `summarize` detects duplicate digests and invalid/malformed JSON files, groups failures by `task_id` and `amde_version`, and intentionally disables tester rankings.
- `verify-rerun` checks suite version, task version, task-to-suite membership, AMDE version compatibility, task seeds, missing/extra comparable metrics, and **all** comparable classification (`accuracy`, `balanced_accuracy`, `f1_macro`, `roc_auc`, `log_loss`, `brier`, `ece`) and regression (`rmse`, `mae`, `r2`) metrics using explicit exact/tolerance policies (runtime metrics are `non_comparable`). When `--time-budget-s` is omitted, it automatically inherits the report's recorded `reproducibility_metadata.time_budget_s` (falling back to `12.0s` for legacy `quick_test` reports and `10.0s` otherwise) while honoring explicit `--time-budget-s` overrides. It marks `REPRODUCED` **only** after an actual **complete** independent rerun matches (incomplete / `PARTIAL_BUDGET_EXHAUSTED` runs remain `UNVERIFIED`) and records canonical comparable-evidence digests (`claimed_result_digest`, `rerun_result_digest`, `matched_digest`).

## 7. Bug Reporting

Failure entries record `task_id`, `category`, `stage`, `message`, `amde_version`, `actn_runner_version`, `seed`, and `sanitized_traceback`. Export a minimal repro config via `report export-repro`. ACTN never creates public GitHub issues automatically; maintainers decide what becomes an issue.

## 8. Privacy Boundaries

Default policy: **Run locally. Store locally. Never upload automatically.**
ACTN collects only `os_family`, `os_release`, `python_version`, `architecture`, `cpu_count_logical`, coarse `ram_gb_bucket`, and versions of relevant ML packages. It does **not** collect usernames, home directories, hostnames, MAC addresses, device/USB serials, credentials, API keys, environment dumps, browser histories, or private datasets.

## 9. Consent & Optional Sharing

No upload command exists in this MVP. Consent is tracked separately for local execution, diagnostics sharing, and benchmark sharing. Always review before exporting:

```bash
amde-actn report sanitize actn_quick.json --preview
amde-actn report sanitize actn_quick.json --output shareable.json --confirm-local-export
```

## 10. Sanitization

`amde_actn.sanitize` redacts runtime home directories, usernames, hostnames, Windows/POSIX/WSL home paths, emails, MAC addresses, non-loopback IPv4 addresses, GitHub/PyPI/AWS/Google/API tokens, bearer headers, and password/secret key-value pairs, and strips forbidden environment keys (`username`, `hostname`, `env`, `api_key`, etc.). Redaction records store only field name, rule name, and count — never the redacted secret.

## 11. Reproduction Workflow

1. Run `amde-actn report validate <file>` (structure + consistency + suspicious metric range checks).
2. Run `amde-actn report export-repro <file> --output repro.json`.
3. Run `amde-actn report verify-rerun <file>` in an isolated clean environment.
4. Compare deviations with `amde-actn report compare`.

## 12. Supported Platforms

Designed for Python `>=3.10,<3.15` on Windows, Linux, and macOS. Check PR/CI evidence for which OS/Python combinations have been executed directly in any given release.

## 13. Known Limitations

- **Memory telemetry:** `max_observed_memory_mb` reflects cooperative periodic sampling (`100 ms` `psutil` RSS when installed) or `tracemalloc` Python heap fallback (not native RSS). Short spikes between samples may be missed; `os_hard_rss_enforced` is always `false`.
- **Time & cancellation boundaries:** `time_budget_s` is passed to AMDE, `duration_s` is observed post-task, and hard subprocess timeouts apply only to compatibility subprocess probes (in-process ML tasks are cooperative). `SIGINT` sets a cooperative cancellation token — an actively running task may finish before the suite stops and exits `130`. Arbitrary native ML calls cannot be forcibly preempted.
- **Digest & reproduction semantics:** `REPRODUCED` means the independent rerun matched within the explicit `exact`/`tolerance` metric policy — `claimed_result_digest` and `rerun_result_digest` can differ when values vary slightly inside tolerance. Duplicate `task_id` entries are strictly rejected and `QUARANTINED` (`matched_digest: null`).
- **Path safety & TOCTOU limits:** All input/output paths reject `..` traversal and symlinks at any existing ancestor, parent, or leaf prior to path resolution (except macOS system root links `/var`, `/tmp`, `/etc`). On POSIX, `dir_fd` + `O_DIRECTORY | O_NOFOLLOW` reduces TOCTOU exposure; complete kernel-level race elimination is not guaranteed on Windows.
- **Browser inspector:** `web/actn.html` performs a lightweight **basic structure check only** — not authoritative full schema validation and never independent reproduction.
- **Non-determinism:** `time_budget_s` runs remain wall-clock bounded; repeatability can vary on heavily loaded hardware.
- **Scientific disclosures unchanged:** `medical_validity_status: NOT_ESTABLISHED`, `VOI: INSUFFICIENT_EVIDENCE_UNCALIBRATED`.

## 14. Troubleshooting

- Missing `numpy`/`scikit-learn`: ML tasks fail cleanly with `COMPATIBILITY_ISSUE` pointing to `amde-automl[v8-classic]`.
- Exit codes: `0` = passed/valid, `1` = failed/partial/validation error, `2` = CLI usage error, `130` = cancelled.
- Oversized JSON (> 5 MiB), non-finite `NaN`/`Infinity`, symlinks, or `..` path traversal are rejected by design.

## 15. Security Boundaries

- Strictly allowlisted declarative task IDs (`TASK_REGISTRY`); zero arbitrary code execution, zero remote shell commands, zero `eval`/`pickle`, zero archive extraction, zero network calls.
- Static web page (`web/actn.html` + `web/actn.js`) runs strictly in local browser memory with unchanged strict CSP (`connect-src 'self'`, zero inline scripts/styles).

## 16. Future Coordinator Architecture (Not Deployed)

`src/amde_actn/coordinator_contract.py` defines an offline contract envelope for a future optional coordinator requiring `schema_version`, `manifest_id`, `issued_at`, `expires_at`, anti-replay `nonce`, `allowed_task_ids`, and signature fields. Even if deployed later, a signed manifest will **never** authorize arbitrary code execution, and local-only mode remains permanent.
