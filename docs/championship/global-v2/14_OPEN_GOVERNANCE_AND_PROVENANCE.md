# 14 — Open Governance & Provenance Framework

## 1. Governance Roles & Checks
- **Protocol Maintainers:** Own `protocol_version_draft.json`, SAP, and dataset hygiene; cannot silently alter active campaign rules.
- **Independent Scientific Reviewers:** Verify Stage B statistical power, split integrity, and pre-registered metric adherence without write privileges over results.
- **Security Reviewers:** Audit container digests, secret scrubbing, and microVM/sandbox boundaries.
- **Conflict-of-Interest (COI) Disclosure:** Because AMDE maintainers run the benchmark, AMDE V7.1 receives identical compute budgets, zero extra contingency retries, automated equal-rules eligibility checks, and mandatory external independent review before declaring any championship verdict.

## 2. RFC Amendment, Appeals & Errata Policies
- **RFC Protocol Amendments:** Every rule change after qualification requires an RFC entry in `DECISION_LOG.md` with rationale, impact assessment, approval record, version increment, and effective date. Active campaigns cannot mutate Stage B rules mid-flight.
- **Competitor Appeals & Dataset Challenges:** Entrants or reviewers may challenge adapter bugs, container incompatibilities, or dataset leakage via versioned issue/RFC dossiers; validated errors produce an immutable erratum and `INVALIDATED` verdict if test integrity is compromised.
- **Historical Preservation & Legal Compliance:** V1, V2, V2.1 bundles (`results/arena/official/*`) are never overwritten. Third-party proprietary/non-commercial weights are never redistributed; datasets are fetched via upstream OpenML/TabArena manifests under their respective licenses.
