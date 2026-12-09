# AMDE Championship Arena — Submission Guide

## 1. Submission Templates
Starter templates and verified working examples are located in `submissions/`:
- AutoML / Model-Only / Foundation Model: `submissions/templates/automl_submission_template.yaml` (`submissions/examples/amde_v5_example.yaml`)
- Discovery System: `submissions/templates/discovery_submission_template.yaml` (`submissions/examples/amde_v6_discovery_example.yaml`)
- Discovered Algorithm Artifact: `submissions/templates/novelty_artifact_template.json` (`submissions/examples/novelty_candidate_example.json`)

## 2. Required Metadata Fields
Every submission must declare:
- `schema_version`: `"1.0.0"`
- `entrant_id`: lowercase slug (`^[a-z0-9][a-z0-9_.-]{1,62}[a-z0-9]$`)
- `entrant_name`, `championship`, `category`
- `source_repository` (`https://...` or `builtin://amde` for built-ins)
- `version`, `commit_sha`, `license`
- `compute_requirements` (`cpu_cores`, `ram_mb`, `gpu_required`)
- `external_api_disclosure` (`uses_external_api: bool`, and `models` if `true`)
- `dependencies` (list of pinned specifiers)
- Novelty submissions additionally require `artifact.format` and `artifact.program`.

## 3. Local Validation Before Opening a PR
Validate any submission locally:

```bash
amde-arena submission validate --file submissions/examples/amde_v5_example.yaml --json
```

On Windows PowerShell:

```powershell
python -m amde.arena.cli submission validate --file submissions\examples\amde_v5_example.yaml --json
```

## 4. Safe PR CI Policy
Pull requests run schema validation, dataset config checks, `amde-arena doctor`, and unit/bundle integrity verification only. PR workflows **never** import or execute untrusted third-party entrant code on GitHub-hosted runners. Official evaluations run separately inside hardened isolated sandboxes (`--network=none`, `--read-only`, `--cap-drop=ALL`, resource-capped subprocess/container workers).
