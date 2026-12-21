---
name: aim-ultra-quota-ops
description: >-
  Hardened deterministic quota-efficiency routing, conservative affected-test
  selection, fail-closed log parsing, safe dataset/checkpoint checks, and
  timeout/path-safe Dynamic Workflows for AIM ULTRA.
---

# AIM ULTRA Quota-Ops Skill (v1.1)

Push deterministic work to local scripts (Tier D). Keep context lean.

## Quick Commands

```powershell
python scripts/quota_ops/core.py git-state
python scripts/quota_ops/core.py route --task-type <type> --files-count <n> --independent-slices <k> --quota-mode <unknown|high|moderate|low> --quota-source <unavailable|ui_observed|cli_usage|reset_expected_unconfirmed>
python scripts/quota_ops/core.py affected-tests --files <path1> <path2>
python scripts/quota_ops/core.py summarize-test-log <path-to-log> --exit-code <rc>
python scripts/quota_ops/core.py validate-ledger docs/quota-ops/ENGINEERING_LEDGER.json
python scripts/quota_ops/core.py inspect-dataset <file.csv|jsonl> --eval-file <eval> --metadata <meta.json> --group-column <col> --timestamp-column <col>
python scripts/quota_ops/core.py inspect-checkpoint <path>
python scripts/quota_ops/core.py summarize-training-log <log> --metric-key <key> --metric-direction <lower|higher>
python scripts/quota_ops/core.py compare-benchmarks <base.json> <cand.json> --metric acc=higher --min-replicates 3
```

## Reusable Hardened Workflows (`run_workflow`)

- `scripts/quota_ops/workflows/repo_audit_workflow.py`
- `scripts/quota_ops/workflows/regression_workflow.py`
- `scripts/quota_ops/workflows/manifest_workflow.py`
- `scripts/quota_ops/workflows/benchmark_workflow.py`
- `scripts/quota_ops/workflows/dataset_workflow.py`
- `scripts/quota_ops/workflows/model_eval_workflow.py`

## References

- [ROUTING_POLICY.md](../../../docs/quota-ops/ROUTING_POLICY.md)
- [ENVIRONMENT_AUDIT.md](../../../docs/quota-ops/ENVIRONMENT_AUDIT.md)
- [ENGINEERING_LEDGER.json](../../../docs/quota-ops/ENGINEERING_LEDGER.json)
