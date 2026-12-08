# AMDE Championship Arena — Four-Layer Novelty Screening (`1.0.0`)

AMDE Championship Arena classifies every candidate optimizer artifact (`CandidateArtifact`) through four sequential layers (`src/amde/arena/novelty/`):

## Layer 1 — Canonical Structural Screening (`canonicalization.py`)
- Normalizes `AlgIRProgram` update equations via `amde.v6.egraph.canonicalize_program` (associativity, commutativity, algebraic identities, involution folding, closed scalar constant folding).
- Extracts canonical AST token multisets both with exact constants (`tokens_exact`) and stripped scalar constants (`tokens_skeleton`) to compute weighted Jaccard similarities.

## Layer 2 — Semantic & Numerical Behavioral Screening (`semantic_fingerprints.py`)
- Executes bounded multi-regime numerical trajectories across small, anisotropic, oscillatory, correlated, and zero-gradient origin inputs.
- Produces a deterministic `behavioral_hash` plus signed log-scaled `delta_vector`, computing cosine similarity, normalized L2 proximity, and bounded `behavioral_similarity` in `[0, 1]`.

## Layer 3 — Prior-Art Comparison (`prior_art.py`)
- Compares every candidate against all built-in AMDE prior-art baselines (`sgd`, `momentum`, `nesterov`, `sign_sgd`, `rmsprop`, `adagrad`, `adam`, `adamw`, `lion`) plus canonical variants (`sophia_diagonal_clip_ref`, `decoupled_sign_wd_ref`).
- Classification mapping (`classification.py`):
  - `REDISCOVERY`: Exact canonical hash match, exact behavioral hash match, or `combined_similarity >= 0.98`.
  - `PARAMETER_VARIANT`: Same operator skeleton (`ast_skeleton_similarity >= 0.92`, or `>= 0.85` with `behavioral_similarity >= 0.92`).
  - `STRUCTURAL_VARIANT` / `FUNCTIONAL_VARIANT`: Substantial overlap with prior-art motifs (`combined_similarity >= 0.65` or `ast_skeleton_similarity >= 0.65`).
  - `CANDIDATE_NOVEL`: Passed Layers 1–3 below variant thresholds; **cannot** carry `INDEPENDENTLY_VALIDATED_NOVEL` yet.

## Layer 4 — Mandatory Human Review & Independent Replication Gate (`review.py`)
- Automatically generates a verifiable SHA-256 `human_review_checklist` documenting nearest prior art, OOD statistical audit summary, and adversarial check status.
- `INDEPENDENTLY_VALIDATED_NOVEL` is granted **only** when `independent_replication_verified == True` **and** a valid signed `HumanReviewRecord` is attached (`decision == "approved_novel"`, non-empty `reviewer`, `reviewed_utc`, and 64-character `independent_replication_sha256`).
- Automated heuristics or LLM judges alone **never** emit `INDEPENDENTLY_VALIDATED_NOVEL`.
