# AMDE Global Championship II (Protocol 2.0.0) — Independent Reproduction Guide

**Purpose:** Step-by-step commands for an external reviewer to verify repository integrity, Python remediations, statistical rules, security boundaries, and non-official staged execution on the frozen candidate SHA.

---

## 1. Verify Repository, Untouched `v7.1.1` Baseline & Manifest Digests

```bash
git rev-parse HEAD
git rev-parse v7.1.1^{commit}   # Expect: 7b033ec7e48f44dcb48f5de8e227ae3a91621c46
python3 scripts/verify_manifest.py
git diff --check
```

## 2. Verify Protocol, Eligibility, Budget & Preflight Gates

```bash
PYTHONPATH=src python3 -m amde.arena.gc2.cli validate-protocol --file docs/championship/global-v2/protocol_version_draft.json
PYTHONPATH=src python3 -m amde.arena.gc2.cli validate-registry --file docs/championship/global-v2/competitor_registry_draft.json --schema docs/championship/global-v2/competitor_registry.schema.json
PYTHONPATH=src python3 -m amde.arena.gc2.cli validate-budget --file docs/championship/global-v2/benchmark_campaign_1367.yaml
PYTHONPATH=src python3 -m amde.arena.gc2.cli preflight --repo-root . --mode OFFICIAL_SANDBOXED
```

Expected behavior:
- `evidence_store_verified` returns `PASS` across all tracked `SHA256SUMS.txt` entries.
- `worker_isolation_verified` passes ONLY on a Linux host where `docker info --format '{{json .Runtimes}}'` advertises live `runsc` (fails closed otherwise).
- `independent_readiness_audit` remains `NOT_RUN` (`ready_for_official_campaign: false`) until signed off for Gate `G13`.

## 3. Run Python GC2 Unit, Security, Statistics & Manifest Suites

```bash
python3 -m pytest -v \
  tests/unit/test_gc2_*.py \
  tests/unit/test_v7_1_1_gc2_and_lifecycle.py \
  tests/unit/test_v7_1_public_surface.py \
  tests/unit/test_manifest_completeness.py
```

Note: `test_http_control_plane_endpoints` and `tests/integration/test_gc2_observatory_vertical_slice.py` require optional `[observatory]` dependencies (`fastapi`, `httpx`, `uvicorn`).

## 4. Reproduce the Non-Official Staged OpenML Worker -> Referee Pipeline

Requires the verified 62-dataset bundle (`dataset_staging_manifest.json` SHA-256 verified):

```bash
DB=/tmp/gc2_repro.sqlite
EV=/tmp/gc2_repro_ev
STAGING=/path/to/AMDE_GC2_STAGED_DATA

PYTHONPATH=src python3 -m amde.arena.gc2.cli cluster-seed \
  --db "$DB" --campaign-id gc2_repro_demo --officiality DEMO_NON_OFFICIAL \
  --stage stage_a_screening --datasets oml_kr_vs_kp oml_diabetes \
  --entrants amde_v7_1_automl --seeds 101

PYTHONPATH=src python3 -m amde.arena.gc2.cli cluster-worker \
  --worker-id repro_worker_1 --provider local_docker --db "$DB" \
  --campaign-id gc2_repro_demo --officiality DEMO_NON_OFFICIAL \
  --repo-root . --staging-dir "$STAGING" --evidence-root "$EV" \
  --max-tasks 4 --submit-artifacts-only

# Evaluate each EVALUATING task against protected staged y_test:
PYTHONPATH=src python3 -m amde.arena.gc2.cli referee-evaluate \
  --db "$DB" --task-id <TASK_ID> --repo-root . \
  --staging-dir "$STAGING" --evidence-root "$EV"

PYTHONPATH=src python3 -m amde.arena.gc2.cli verify-chain --db "$DB"
PYTHONPATH=src python3 -m amde.arena.gc2.cli cluster-status --db "$DB" --campaign-id gc2_repro_demo --include-demo
```

## 5. Run Staged OpenML Dry-Run (`GC2CampaignRunner`)

```bash
PYTHONPATH=src python3 -m amde.arena.gc2.cli run-staged-dry-run \
  --repo-root . --db /tmp/gc2_dryrun.sqlite --evidence-root /tmp/gc2_dryrun_ev \
  --staging-dir "$STAGING" --datasets oml_diabetes oml_credit_g \
  --entrants amde_v7_1_automl --seeds 101 --budget-s 5.0
```
