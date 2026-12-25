# AMDE V8 Failure Knowledge System

This directory defines the schema, templates, and integrity rules for AMDE V8's permanent engineering failure knowledge base.

- **On `main`:** Houses the canonical schema (`schema/failure-record.schema.json`), authoring templates (`templates/`), and governance policy so validators and PRs stay aligned.
- **On branch `failure-knowledge`:** Houses the full populated knowledge base across `incidents/`, `bugs/`, `root-causes/`, `regression-cases/`, `failed-experiments/`, `failed-hypotheses/`, `performance-regressions/`, `security-findings/`, `compatibility-failures/`, `prevention-rules/`, `recovery-procedures/`, `anti-patterns/`, and `knowledge-index/INDEX.json`.

## Knowledge Flow (AGKTI Integration)

`AMDE Engineering / CI` → `failure-knowledge` → `VERIFIED Root Cause` → `VERIFIED Prevention Rule` → `AGKTI` (canonical engineering memory) → `AMDE / SECS prevention & risk evaluation`.

AGKTI (`c90abbb8b4ee5bcd8562746301da4b68d3d3a568`, package `1.1.0`) remains the canonical engineering-memory system. This knowledge base **references** AGKTI rules (e.g., `PR-029`) without duplicating or competing with AGKTI's database.

## Critical Integrity Rules

1. Never invent a root cause.
2. Never promote an unverified hypothesis into a prevention rule.
3. Preserve resolved, unresolved, and deferred failures alike — never erase a failure after fixing it.
4. Preserve negative experimental results and falsified hypotheses.
5. Cite exact source commits, CI run IDs/URLs, and evidence hashes.
6. Keep raw multi-megabyte logs and secrets out of Git.
7. Every prevention rule must trace to a `VERIFIED` root cause and a regression test (or an explicitly documented reason why one is impossible).
