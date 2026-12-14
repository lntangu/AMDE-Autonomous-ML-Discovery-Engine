# 14 — Open Governance, Legal Compliance & Provenance Framework

## 1. Open-by-Default Artifacts
Subject to upstream third-party software/weight licenses and secret redaction, Championship II publishes:
- Charter, Rulebook, Eligibility Report (`03`–`06`), 1,367 Protocol & Dataset Policy (`07`, `dataset_staging_manifest.json`), Statistical Analysis Plan (`08`), Adaptive Policy (`09`), Execution Architecture & Security Threat Model (`10`–`11`), Acceptance Gates (`18`), Decision Log, Execution Journal.
- Full implementation (`src/amde/arena/gc2/`), Dockerfiles (`docker/gc2/`), adapter qualification telemetry (`adapter_qualification_report.json`), Observatory UI/API (`web/observatory/`), SHA-256 repository manifest (`SHA256SUMS.txt`), and immutable V1/V2/V2.1 historical bundles (`results/arena/official/*`).
- Zero credentials, API keys, private signing material, or host user paths are stored or emitted by APIs (`scrub_secrets()`).

## 2. Roles & Conflict-of-Interest (COI) Policy
- **Protocol Maintainers:** Own protocol schemas, adapter integration, and dataset hygiene; prohibited from mutating Stage B rules mid-campaign.
- **Independent Scientific & Security Reviewers:** Audit statistical inference, track isolation, container hardening, and SHA-bound code without write access to competition code or test outcomes.
- **COI Mitigation:** AMDE maintainers run the benchmark; therefore AMDE V7.1 receives identical `small`/`medium`/`large` timeouts, zero extra contingency retries, identical split seeds, automated `evaluate_entrant_eligibility()` parity checks, and mandatory separate exact-SHA independent audit before releasing any official winner claim.

## 3. Formal Operational Policies
- **Protocol Freezing & RFC Amendments:** All metrics, fixed skill baselines, and Stage B tasks are frozen in `protocol_version_draft.json` and `benchmark_campaign_1367.yaml` prior to Stage B start. Post-freeze changes require a versioned RFC entry in `DECISION_LOG.md` documenting rationale, statistical impact, maintainer + independent reviewer sign-off, version bump, and effective date. Active campaigns cannot change scoring rules after seeing outcomes.
- **Competitor Appeals & Dataset Challenges:** Entrants or external researchers may submit reproducible challenges for adapter configuration bugs, version mismatches (e.g., proprietary license drift), or dataset leakage. Verified defects trigger either a frozen protocol patch before Stage B or an immutable versioned erratum.
- **Corrections, Disqualification & Reinstatement:** Confirmed rule violations (e.g., runtime network phone-home, holdout test label leakage, unauthorized GPU/thread overrun) result in run/entrant `INVALIDATED` / `NOT_ELIGIBLE` status in public standings without erasing raw failure logs. Reinstatement requires a verified clean PR + full 8-check re-qualification + independent audit sign-off.
- **Historical Preservation:** V1, V2, V2.1, V6, V7 Alpha, and V7.1 artifacts, tags, and `release-amde-automl` remain strictly immutable. Any historical correction appends a checksummed erratum rather than altering historical outputs.
- **Protocol Version Traceability:** Every run record, event chain entry, CSV export, and API response carries explicit `protocol_version` (`2.0.0`), `campaign_id`, and `officiality` (`OFFICIAL_SANDBOXED` vs `DEMO_NON_OFFICIAL`).
