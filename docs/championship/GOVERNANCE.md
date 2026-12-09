# AMDE Championship Arena — Governance & Release Integrity

## 1. Roles & Responsibilities
- **Protocol Maintainers:** Own `src/amde/arena/protocol.py`, statistical methodology, split leakage rules, and prior-art coverage. Changes to ranking rules increment `ARENA_PROTOCOL_VERSION`.
- **Novelty Reviewers (Layer 4):** Independently inspect `CANDIDATE_NOVEL` dossiers (`canonicalization`, `behavioral_fingerprint`, `prior_art_similarity`, OOD stability, and PyTorch/NumPy cross-framework replication) before issuing any signed `HumanReviewRecord`.
- **Referees / Official Runners:** Operate hardened isolated runners (`--network=none`, `--read-only`, `--cap-drop=ALL`) and commit signed SHA-256 bundles into `results/arena/official/`.

## 2. Branch & Pull Request Rules
- `release-amde-automl` remains the stable production branch; Championship Arena contributions target feature/review PRs without modifying historical Campaign 2 / Hardware Matrix evidence archives (`research/v6/artifacts/*`, `benchmarks/v6_hardware_matrix/results/*`).
- Every new codebase artifact is tracked cleanly in `SHA256SUMS.txt` via `scripts/generate_manifest.py` and verified by `scripts/verify_manifest.py`.

## 3. Standing Promotion & Withdrawal Rules
- Official standings require verified `OFFICIAL_SANDBOXED` bundles stored under `results/arena/official/`.
- Community and smoke runs under `results/arena/community/` are clearly tagged as non-official and rendered in a separate section.
- If a reproducible defect or data leakage vulnerability is discovered in an existing official bundle, the run stays archived with an explicit retraction/erratum note rather than silently mutating historical JSON files.
