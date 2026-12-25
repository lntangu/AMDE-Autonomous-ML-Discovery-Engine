# Security and Public Disclosure Audit (Part 4)

- **Full V8 history scan (`357` blobs, `45` commits):** `0` GitHub PATs/tokens, `0` AWS keys, `0` private keys, `0` OpenAI/Slack/Google keys, `0` non-local email addresses inside blobs.
- **Findings remediated via sanitized public import:**
  - `24` V8 HEAD files (and `38` historical blobs) contained local WSL2/Windows paths (`/home/lnta/...`, `C:\Users\Admin\...`). All V8 source/docs/logs/governance/tests/manifests were sanitized to portable placeholders (`<UNIFIED_REPO_ROOT>`, `<OFFLINE_ARCHIVE_ROOT>`, etc.) and `src/amde_v75/core.py` / `tests/test_v75_foundation.py` now default to `vendor/agkti_eng_pkg_v1.1.0`.
  - `tests/test_phase_d_hardening.py` contains synthetic RFC-1918 test literal `10.0.0.1` (not real infrastructure).
  - **Disclosed exception (hash-pinned):** `vendor/agkti_eng_pkg_v1.1.0/{findings.jsonl,source_registry.json}` retain 2 benign local path references to preserve exact cryptographic pin `package_sha256` verified by `tests/test_agkti_pin.py` (zero credentials, zero PII).
  - **Dataset redistribution:** `evidence/phase_ac_corpus_manifest.json` contains metadata/hashes only (`0` raw `RESEARCH_REFERENCE_ONLY_DO_NOT_REDISTRIBUTE` payloads).
  - **Private history:** Original unsanitized V8 commits remain solely inside the protected offline bundle (`AMDE_V8_PRE_UNIFICATION_*.bundle`).
