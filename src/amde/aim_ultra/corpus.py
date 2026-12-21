"""DATA-002: License-clean, deduplicated, decontaminated, split-isolated AMDE corpus pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence
import unicodedata

import numpy as np

from .amf.benchmark import (
    AMDE_TASK_CATEGORIES,
    build_default_amde_benchmark_suite,
    build_expanded_amde_benchmark_suite,
)
from .amf.registry import LicensePolicy
from .contracts import (
    CanonicalRecord,
    ContractValidationError,
    DataLeakageError,
    LicenseViolationError,
    QuarantineBlockedError,
    SCHEMA_VERSION,
    SplitRole,
    TamperDetectedError,
    UNTRUSTED_ROLES,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    scan_forbidden_keys,
    sha256_canonical,
    sha256_text,
    strict_canonical_json,
    utc_now_iso,
)
from .failure_atlas import FailureAtlas, FailureRecord
from .ir import (
    AlgIRProgram,
    IRType,
    canonicalize_program,
    const_node,
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    make_sign_momentum_program,
    op_node,
    validate_program,
    var_node,
)
from .memory import ContinualKnowledgeStore, KnowledgeEntry
from .providers.base import DatasetGovernanceRecord

_FORBIDDEN_INGEST_SPLITS: frozenset[SplitRole] = frozenset(
    {
        SplitRole.VALIDATION,
        SplitRole.SEALED_HOLDOUT,
        SplitRole.OOD_GENERATOR_HOLDOUT,
    }
)

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _normalize_text(text: str) -> str:
    """Canonical NFKC, Cf-stripped, whitespace-collapsed, lowercased normalization for dedup & decontamination."""
    nfkc = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf")
    return " ".join(cleaned.split()).strip().lower()


_WORD_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def _tokenize_words(norm_text: str) -> list[str]:
    """Extract normalized word tokens, stripping surrounding punctuation to block punctuation evasion."""
    return _WORD_TOKEN_RE.findall(norm_text)


def _word_ngrams(tokens: Sequence[str], n: int) -> set[str]:
    if n <= 0 or len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _char_ngrams(norm_text: str, n: int) -> set[str]:
    """Character n-grams over punctuation-stripped canonicalized text."""
    canon = " ".join(_tokenize_words(norm_text))
    if n <= 0 or len(canon) < n:
        return set()
    return {canon[i : i + n] for i in range(len(canon) - n + 1)}


def _shingles_for_jaccard(prompt: str, completion: str) -> set[str]:
    """Build deterministic token 3-gram + char 4-gram shingle set for near-duplicate detection."""
    combined = _normalize_text(f"{prompt} {completion}")
    tokens = _tokenize_words(combined)
    shingles: set[str] = set()
    for i in range(max(0, len(tokens) - 2)):
        shingles.add(f"w3:{' '.join(tokens[i : i + 3])}")
    for i in range(max(0, len(combined) - 3)):
        shingles.add(f"c4:{combined[i : i + 4]}")
    if not shingles and combined:
        shingles.add(f"raw:{combined}")
    return shingles


def _record_feature_vector(rec: "CorpusRecord", *, hash_bins: int = 32) -> np.ndarray:
    """Deterministic numeric feature vector over normalized text for duplicate grouping & leakage audit."""
    nprompt = _normalize_text(rec.prompt)
    ncomp = _normalize_text(rec.completion)
    combined = f"{nprompt}\x00{ncomp}"
    p_toks = _tokenize_words(nprompt)
    c_toks = _tokenize_words(ncomp)

    vec = np.zeros(8 + hash_bins, dtype=np.float64)
    vec[0] = float(len(nprompt))
    vec[1] = float(len(ncomp))
    vec[2] = float(len(p_toks))
    vec[3] = float(len(c_toks))
    vec[4] = float(sum(1 for ch in nprompt if ch.isdigit()))
    vec[5] = float(sum(1 for ch in ncomp if ch.isdigit()))
    vec[6] = float(sum(1 for ch in ncomp if ch in "{}[]\":"))
    vec[7] = float(len(set(p_toks + c_toks)))

    for i in range(max(1, len(combined) - 2)):
        gram = combined[i : i + 3]
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest, "little") % hash_bins
        vec[8 + bucket] += 1.0
    return vec


def _records_to_feature_matrix(records: Sequence["CorpusRecord"]) -> np.ndarray:
    if not records:
        return np.empty((0, 40), dtype=np.float64)
    return np.vstack([_record_feature_vector(r) for r in records])


def _validate_safe_output_path(path: str | Path) -> Path:
    raw = str(path)
    if not raw.strip():
        raise TamperDetectedError("Corpus output path must be non-empty")
    if any(ord(ch) < 32 for ch in raw):
        raise TamperDetectedError(f"Control character rejected in corpus path: {raw!r}")
    target = Path(path)
    parts = target.parts[1:] if target.is_absolute() and target.anchor else target.parts
    for part in parts:
        if part in ("", ".", ".."):
            raise TamperDetectedError(f"Traversal segment rejected in corpus path: {raw!r}")
        if part.endswith(".") or part.endswith(" "):
            raise TamperDetectedError(f"Trailing dot or space rejected in corpus path: {raw!r}")
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise TamperDetectedError(f"Reserved Windows device name rejected in corpus path: {raw!r}")

    cur = target
    while True:
        if cur.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at corpus path: {cur}")
        if cur.parent == cur:
            break
        cur = cur.parent
    return target


def _atomic_write_text(path: Path, text: str) -> str:
    """Symlink-checked atomic write via mkstemp + fsync + os.replace returning file SHA-256."""
    from amde.arena.artifacts.hashing import sha256_file

    target = _validate_safe_output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_corpus_", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return sha256_file(target)


@dataclass(frozen=True)
class CorpusRecord(CanonicalRecord):
    """Canonical training/eval corpus item with strict license, split, category, and digest validation."""

    record_id: str
    source_id: str
    license_spdx: str
    split_role: SplitRole
    task_category: str
    generator_family: str
    prompt: str
    completion: str
    prompt_sha256: str
    record_sha256: str
    duplicate_group_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.record_id, "record_id", max_len=256)
        require_non_empty_str(self.source_id, "source_id", max_len=256)
        require_non_empty_str(self.license_spdx, "license_spdx", max_len=128)
        if not isinstance(self.split_role, SplitRole):
            object.__setattr__(self, "split_role", SplitRole(self.split_role))
        require_non_empty_str(self.task_category, "task_category", max_len=128)
        if self.task_category not in AMDE_TASK_CATEGORIES:
            raise ContractValidationError(f"Unknown AMDE task_category: {self.task_category!r}")
        require_non_empty_str(self.generator_family, "generator_family", max_len=256)
        require_non_empty_str(self.prompt, "prompt", max_len=262_144)
        require_non_empty_str(self.completion, "completion", max_len=262_144)
        require_sha256(self.prompt_sha256, "prompt_sha256")
        require_sha256(self.record_sha256, "record_sha256")
        if self.duplicate_group_id is not None:
            require_non_empty_str(self.duplicate_group_id, "duplicate_group_id", max_len=128)
        meta_copy = dict(self.metadata)
        scan_forbidden_keys(meta_copy)
        strict_canonical_json(meta_copy)
        object.__setattr__(self, "metadata", meta_copy)

    @classmethod
    def create(
        cls,
        *,
        record_id: str,
        source_id: str,
        license_spdx: str,
        split_role: SplitRole,
        task_category: str,
        generator_family: str,
        prompt: str,
        completion: str,
        duplicate_group_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "CorpusRecord":
        norm_p = _normalize_text(prompt)
        norm_c = _normalize_text(completion)
        p_sha = sha256_text(norm_p)
        r_sha = sha256_canonical(
            {
                "task_category": task_category,
                "prompt": norm_p,
                "completion": norm_c,
            }
        )
        return cls(
            record_id=record_id,
            source_id=source_id,
            license_spdx=license_spdx,
            split_role=split_role,
            task_category=task_category,
            generator_family=generator_family,
            prompt=prompt,
            completion=completion,
            prompt_sha256=p_sha,
            record_sha256=r_sha,
            duplicate_group_id=duplicate_group_id,
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class DecontaminationReport(CanonicalRecord):
    """Audit report verifying zero normalized-hash and n-gram overlap against held-out eval suites."""

    corpus_id: str
    total_checked: int
    eval_prompt_count: int
    ngram_sizes: tuple[int, ...]
    overlap_count: int
    removed_count: int
    exact_hash_overlaps: int
    ngram_overlaps: int
    removed_record_ids: tuple[str, ...]
    overlap_details: tuple[dict[str, Any], ...]
    passed: bool
    checked_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class CorpusManifest(CanonicalRecord):
    """Immutable manifest for a materialized, decontaminated, split-isolated AMDE corpus."""

    corpus_id: str
    license_policy_hash: str
    total_raw: int
    total_kept: int
    duplicates_removed: int
    near_duplicates_removed: int
    decontamination_ngrams: tuple[int, ...]
    overlap_count: int
    leakage_audit_passed: bool
    split_counts: dict[str, int]
    split_sha256: dict[str, str]
    source_records: tuple[DatasetGovernanceRecord, ...]
    manifest_sha256: str
    created_at: str = field(default_factory=utc_now_iso)
    decontaminated_removed: int = 0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.corpus_id, "corpus_id", max_len=256)
        require_sha256(self.license_policy_hash, "license_policy_hash")
        require_int_not_bool(self.total_raw, "total_raw", min_value=0)
        require_int_not_bool(self.total_kept, "total_kept", min_value=0)
        require_int_not_bool(self.duplicates_removed, "duplicates_removed", min_value=0)
        require_int_not_bool(self.near_duplicates_removed, "near_duplicates_removed", min_value=0)
        require_int_not_bool(self.overlap_count, "overlap_count", min_value=0)
        require_sha256(self.manifest_sha256, "manifest_sha256")
        object.__setattr__(self, "split_counts", dict(self.split_counts))
        object.__setattr__(self, "split_sha256", dict(self.split_sha256))

    def expected_manifest_sha256(self) -> str:
        """Recompute canonical SHA-256 digest over manifest body fields (excluding manifest_sha256)."""
        manifest_body = {
            "corpus_id": self.corpus_id,
            "license_policy_hash": self.license_policy_hash,
            "total_raw": int(self.total_raw),
            "total_kept": int(self.total_kept),
            "duplicates_removed": int(self.duplicates_removed),
            "near_duplicates_removed": int(self.near_duplicates_removed),
            "decontaminated_removed": int(self.decontaminated_removed),
            "decontamination_ngrams": list(self.decontamination_ngrams),
            "overlap_count": int(self.overlap_count),
            "leakage_audit_passed": bool(self.leakage_audit_passed),
            "split_counts": dict(self.split_counts),
            "split_sha256": dict(self.split_sha256),
            "source_records": [s.to_dict() for s in self.source_records],
            "created_at": self.created_at,
        }
        return sha256_canonical(manifest_body)

    def verify_integrity(self) -> bool:
        """Verify stored manifest_sha256 matches recomputed canonical manifest digest."""
        return self.manifest_sha256 == self.expected_manifest_sha256()


def _make_damped_sgd_program(scale: float, clip_bound: float) -> AlgIRProgram:
    g = var_node("g")
    lr = var_node("lr")
    c_zero = const_node(0.0)
    c_scale = const_node(scale)
    c_bound = const_node(clip_bound)
    clipped_g = op_node("clip_sym", g, c_bound)
    delta = op_node("mul", op_node("mul", lr, c_scale), clipped_g)
    return AlgIRProgram(
        m_expr=c_zero,
        v_expr=c_zero,
        delta_expr=delta,
        name=f"clipped_sgd_{scale:.2f}",
    )


def _make_softsign_momentum_program(beta: float) -> AlgIRProgram:
    g = var_node("g")
    m = var_node("m")
    lr = var_node("lr")
    m_expr = op_node("lerp", m, g, const_node(1.0 - beta))
    v_expr = const_node(0.0)
    delta = op_node("mul", lr, op_node("softsign", m_expr))
    return AlgIRProgram(
        m_expr=m_expr,
        v_expr=v_expr,
        delta_expr=delta,
        name=f"softsign_mom_{beta:.2f}",
    )


def build_deterministic_amde_seed_records(
    *,
    seed: int = 42,
    count_per_category: int = 4,
    license_spdx: str = "apache-2.0",
    source_id: str = "amde_deterministic_seed_v1",
) -> list[CorpusRecord]:
    """Generate deterministic, eval-disjoint AMDE training pairs across all 7 categories."""
    require_int_not_bool(seed, "seed", min_value=0)
    require_int_not_bool(count_per_category, "count_per_category", min_value=1, max_value=32)

    # Build validated canonical/unrolled AlgIR v2 optimizer programs (all structurally distinct).
    raw_programs: list[tuple[str, AlgIRProgram, str]] = [
        ("algir_sgd_fam", make_sgd_program(), "stateless steepest descent using gradient and learning rate"),
        ("algir_mom_fam", make_momentum_program(0.9), "exponentially smoothed velocity accumulator beta 0.9"),
        ("algir_adam_fam", make_adam_like_program(0.9, 0.99), "adaptive first and second moment preconditioning"),
        ("algir_sign_fam", make_sign_momentum_program(0.9), "bounded sign update over momentum trace"),
        ("algir_clipped_fam", _make_damped_sgd_program(0.75, 2.0), "symmetric gradient clipping threshold 2.0"),
        ("algir_softsign_fam", _make_softsign_momentum_program(0.88), "smooth softsign saturation on velocity"),
    ]
    algir_items: list[tuple[str, str, str]] = []
    for idx, (fam, prog, desc) in enumerate(raw_programs):
        canon = canonicalize_program(prog, use_egraph=False).canonical_program
        validate_program(canon)
        prompt = (
            f"Synthesize {desc} as rule '{canon.name}' "
            f"(tag={seed + idx}, spec={canon.ir_version})."
        )
        completion = strict_canonical_json(canon.to_dict(include_metadata=False))
        algir_items.append((fam, prompt, completion))

    category_bank: dict[str, list[tuple[str, str, str]]] = {
        "typed_algir_proposal": algir_items,
        "algorithm_reasoning": [
            (
                "dse_macro_fam_a",
                "Determine the DSE tier when compressing repeated arithmetic motifs into a reusable alias without altering expressivity.",
                strict_canonical_json({"answer": "type_2_compressive_abstraction"}),
            ),
            (
                "dse_repr_fam_b",
                "Identify the DSE tier when changing parameter coordinate layout while preserving semantic equivalence.",
                strict_canonical_json({"answer": "type_4_representation_change"}),
            ),
            (
                "dse_meta_fam_c",
                "Identify the DSE tier when modifying search scheduling hyperparameters over an unchanged operator basis.",
                strict_canonical_json({"answer": "type_5_meta_space_change"}),
            ),
            (
                "ver_prop_fam_d",
                "Name the verification step that checks numerical invariance under coordinate sign flips or scaling.",
                strict_canonical_json({"answer": "metamorphic_check"}),
            ),
        ],
        "structured_output_validity": [
            (
                "schema_run_fam_a",
                "Produce a compact JSON object with fields run_tag, step_budget, and converged_flag.",
                strict_canonical_json({"run_tag": "opt_01", "step_budget": 16, "converged_flag": True}),
            ),
            (
                "schema_cache_fam_b",
                "Produce a compact JSON object with fields cache_key_hex, hit_status, and execution_mode.",
                strict_canonical_json({"cache_key_hex": "a" * 64, "hit_status": False, "execution_mode": "verified"}),
            ),
            (
                "schema_lease_fam_c",
                "Produce a compact JSON object with fields lease_owner, worker_threads, and max_rss_mib.",
                strict_canonical_json({"lease_owner": "sandbox_worker", "worker_threads": 1, "max_rss_mib": 1024.0}),
            ),
            (
                "schema_wal_fam_d",
                "Produce a compact JSON object with fields event_seq, actor_role, and chain_digest.",
                strict_canonical_json({"event_seq": 1, "actor_role": "VERIFIER", "chain_digest": "b" * 64}),
            ),
        ],
        "experiment_planning": [
            (
                "plan_fwer_fam_a",
                "State the sequential step-down multiple testing procedure preferred for preregistered multi-arm discovery comparisons.",
                strict_canonical_json({"answer": "holm_step_down"}),
            ),
            (
                "plan_power_fam_b",
                "Specify which hypothesis field locks target statistical sensitivity before executing benchmark arms.",
                strict_canonical_json({"answer": "target_power"}),
            ),
            (
                "plan_budget_fam_c",
                "Name the experimental fairness rule requiring identical evaluation steps and compute across competing arms.",
                strict_canonical_json({"answer": "matched_compute_budget"}),
            ),
            (
                "plan_ood_fam_d",
                "Identify the split category reserved strictly for unseen generator mechanisms during final scoring.",
                strict_canonical_json({"answer": "ood_generator_holdout"}),
            ),
        ],
        "failure_diagnosis": [
            (
                "diag_nan_fam_a",
                "Classify the failure state when an optimizer step produces non-finite IEEE-754 floating outputs.",
                strict_canonical_json({"answer": "candidate_divergence"}),
            ),
            (
                "diag_chain_fam_b",
                "Classify the integrity fault when an append-only ledger entry fails SHA-256 chain linkage.",
                strict_canonical_json({"answer": "broken_chain"}),
            ),
            (
                "diag_symlink_fam_c",
                "Classify the security rejection triggered when an artifact destination resolves across a symbolic link.",
                strict_canonical_json({"answer": "tamper_detected"}),
            ),
            (
                "diag_lic_fam_d",
                "Classify the eligibility denial raised when a dataset carries a non-commercial license tag.",
                strict_canonical_json({"answer": "license_violation"}),
            ),
        ],
        "tool_calling_orchestration": [
            (
                "tool_canon_fam_a",
                "Format a JSON invocation for canonicalize_algir using max_passes=6 and use_egraph=false.",
                strict_canonical_json({"tool": "canonicalize_algir", "args": {"max_passes": 6, "use_egraph": False}}),
            ),
            (
                "tool_probe_fam_b",
                "Format a JSON invocation for sample_memory_footprint with include_commit=true.",
                strict_canonical_json({"tool": "sample_memory_footprint", "args": {"include_commit": True}}),
            ),
            (
                "tool_psi_fam_c",
                "Format a JSON invocation for compute_psi_drift with bins=10.",
                strict_canonical_json({"tool": "compute_psi_drift", "args": {"bins": 10}}),
            ),
            (
                "tool_replay_fam_d",
                "Format a JSON invocation for replay_evidence_bundle with strict_digest=true.",
                strict_canonical_json({"tool": "replay_evidence_bundle", "args": {"strict_digest": True}}),
            ),
        ],
        "long_context_analysis": [
            (
                "ctx_env_fam_a",
                ("Worker isolation env scrub confirmed OMP_NUM_THREADS=1. " * 22)
                + "Identify the thread cap value enforced across worker BLAS libraries.",
                strict_canonical_json({"answer": "1"}),
            ),
            (
                "ctx_dtype_fam_b",
                ("Accelerator precision audit completed for fp16 and int8 kernels. " * 22)
                + "Name the integer quantization bit-width that halves byte footprint relative to int8.",
                strict_canonical_json({"answer": "int4"}),
            ),
            (
                "ctx_vault_fam_c",
                ("Custodian quota ledger recorded zero unauthorized holdout reads. " * 22)
                + "Identify which authority role holds exclusive custody over sealed evaluation partitions.",
                strict_canonical_json({"answer": "holdout_custodian"}),
            ),
            (
                "ctx_cas_fam_d",
                ("Content-addressed cache lookup skipped during blind evaluation mode. " * 22)
                + "Identify the cache execution mode that enforces complete bypass on sealed splits.",
                strict_canonical_json({"answer": "blind_holdout"}),
            ),
        ],
    }

    records: list[CorpusRecord] = []
    for cat in AMDE_TASK_CATEGORIES:
        bank = category_bank[cat]
        for idx in range(count_per_category):
            fam, prompt, completion = bank[idx % len(bank)]
            variant_suffix = "" if idx < len(bank) else f" [variant={seed + idx}]"
            rec_prompt = f"{prompt}{variant_suffix}"
            rec_fam = fam if idx < len(bank) else f"{fam}_v{idx}"
            records.append(
                CorpusRecord.create(
                    record_id=f"seed_{cat}_{seed}_{idx:03d}",
                    source_id=source_id,
                    license_spdx=license_spdx,
                    split_role=SplitRole.TRAIN,
                    task_category=cat,
                    generator_family=rec_fam,
                    prompt=rec_prompt,
                    completion=completion,
                    metadata={"seed": seed, "index": idx, "origin": "deterministic_amde_seed"},
                )
            )
    return records


class CorpusBuilder:
    """Governance-enforcing corpus builder: license checks, 3-stage dedup, decontamination, isolated splits."""

    def __init__(
        self,
        *,
        corpus_id: str = "amde-corpus-v1",
        license_policy: LicensePolicy | None = None,
        seed: int = 42,
        near_dup_threshold: float = 0.85,
        ngram_sizes: tuple[int, ...] = (8, 13),
    ) -> None:
        self.corpus_id = require_non_empty_str(corpus_id, "corpus_id", max_len=128)
        self.license_policy = license_policy or LicensePolicy()
        self.seed = require_int_not_bool(seed, "seed", min_value=0)
        self.near_dup_threshold = require_finite_float(
            near_dup_threshold, "near_dup_threshold", min_value=0.05, max_value=1.0
        )
        if not ngram_sizes:
            raise ContractValidationError("ngram_sizes must be non-empty")
        self.ngram_sizes = tuple(require_int_not_bool(n, "ngram_size", min_value=2, max_value=64) for n in ngram_sizes)
        self._records: list[CorpusRecord] = []
        self._source_records: list[DatasetGovernanceRecord] = []
        self._allowed_licenses_norm: frozenset[str] = frozenset(
            lic.strip().lower() for lic in self.license_policy.allowed_licenses
        )

    def _validate_license(self, license_spdx: str, *, context: str) -> None:
        norm = require_non_empty_str(license_spdx, "license_spdx", max_len=128).strip().lower()
        if norm not in self._allowed_licenses_norm:
            raise LicenseViolationError(
                f"Disallowed license {license_spdx!r} in {context}; allowed={sorted(self._allowed_licenses_norm)}"
            )

    @staticmethod
    def _validate_training_split_role(split_role: SplitRole, *, context: str) -> None:
        if not isinstance(split_role, SplitRole):
            split_role = SplitRole(split_role)
        if split_role in _FORBIDDEN_INGEST_SPLITS or split_role != SplitRole.TRAIN:
            raise DataLeakageError(
                f"SplitRole.{split_role.value} is forbidden during training corpus ingestion ({context}); "
                "only SplitRole.TRAIN is permitted"
            )

    def add_record(self, rec: CorpusRecord) -> CorpusRecord:
        self._validate_license(rec.license_spdx, context=f"record:{rec.record_id}")
        self._validate_training_split_role(rec.split_role, context=f"record:{rec.record_id}")
        self._records.append(rec)
        return rec

    def add_seed_records(self, *, count_per_category: int = 4) -> list[CorpusRecord]:
        seeds = build_deterministic_amde_seed_records(seed=self.seed, count_per_category=count_per_category)
        for rec in seeds:
            self.add_record(rec)
        return seeds

    def ingest_knowledge_entries(
        self,
        entries_or_store: ContinualKnowledgeStore | Sequence[KnowledgeEntry],
        *,
        license_spdx: str = "apache-2.0",
        source_id: str = "continual_knowledge_store",
    ) -> list[CorpusRecord]:
        """Ingest verified TRAIN entries from ContinualKnowledgeStore (rejects validation/holdout/untrusted)."""
        self._validate_license(license_spdx, context=source_id)
        entries: Sequence[KnowledgeEntry] = (
            entries_or_store.export_training_records(allow_dev_split=False)
            if isinstance(entries_or_store, ContinualKnowledgeStore)
            else entries_or_store
        )
        added: list[CorpusRecord] = []
        for entry in entries:
            self._validate_training_split_role(entry.split_role, context=f"knowledge_entry:{entry.entry_id}")
            if not entry.verified or entry.source_role in UNTRUSTED_ROLES:
                raise QuarantineBlockedError(
                    f"Unverified or untrusted KnowledgeEntry {entry.entry_id!r} cannot enter corpus"
                )
            cat = "failure_diagnosis" if entry.kind == "trajectory_failure" else "algorithm_reasoning"
            prompt = (
                f"Analyze verified AMDE memory entry '{entry.key}' "
                f"(kind={entry.kind}, family={entry.generator_family})."
            )
            completion = strict_canonical_json(
                {
                    "answer": str(entry.value) if not isinstance(entry.value, Mapping) else strict_canonical_json(entry.value),
                    "entry_id": entry.entry_id,
                    "verified": True,
                }
            )
            rec = CorpusRecord.create(
                record_id=f"mem_{entry.entry_id}",
                source_id=source_id,
                license_spdx=license_spdx,
                split_role=SplitRole.TRAIN,
                task_category=cat,
                generator_family=entry.generator_family,
                prompt=prompt,
                completion=completion,
                metadata={
                    "entry_id": entry.entry_id,
                    "kind": entry.kind,
                    "dataset_materialized_sha256": entry.dataset_materialized_sha256,
                },
            )
            self.add_record(rec)
            added.append(rec)
        return added

    def ingest_failure_atlas(
        self,
        atlas_or_records: FailureAtlas | Sequence[FailureRecord | Mapping[str, Any]],
        *,
        license_spdx: str = "apache-2.0",
        source_id: str = "failure_atlas",
    ) -> list[CorpusRecord]:
        """Ingest FailureAtlas diagnostics (strictly enforcing TRAIN split isolation)."""
        self._validate_license(license_spdx, context=source_id)
        rows: Sequence[Any] = (
            atlas_or_records.query() if isinstance(atlas_or_records, FailureAtlas) else atlas_or_records
        )
        added: list[CorpusRecord] = []
        for raw in rows:
            item = raw.to_dict() if isinstance(raw, FailureRecord) else dict(raw)
            meta = dict(item.get("metadata") or {})
            scan_forbidden_keys(meta)
            raw_split = meta.get("split_role")
            if raw_split is not None:
                self._validate_training_split_role(SplitRole(raw_split), context=f"failure_atlas:{item.get('failure_id')}")
            fid = require_non_empty_str(item.get("failure_id"), "failure_id", max_len=128)
            comp = require_non_empty_str(item.get("component"), "component", max_len=128)
            cat_val = str(item.get("category", "FAILED")).strip().lower()
            err_type = require_non_empty_str(item.get("error_type"), "error_type", max_len=128)
            summary = require_non_empty_str(item.get("summary"), "summary", max_len=2048)
            tfam = item.get("task_family") or f"atlas_{comp}"
            hint = item.get("remediation_hint") or ""
            prompt = (
                f"Diagnose AMDE fault in component '{comp}' (error_type={err_type}): {summary}"
            )
            completion = strict_canonical_json(
                {
                    "answer": cat_val,
                    "failure_id": fid,
                    "error_type": err_type,
                    "remediation_hint": str(hint),
                }
            )
            rec = CorpusRecord.create(
                record_id=f"atlas_{fid}",
                source_id=source_id,
                license_spdx=license_spdx,
                split_role=SplitRole.TRAIN,
                task_category="failure_diagnosis",
                generator_family=str(tfam),
                prompt=prompt,
                completion=completion,
                metadata={"failure_id": fid, "component": comp, **meta},
            )
            self.add_record(rec)
            added.append(rec)
        return added

    def ingest_external_records(
        self,
        records: Sequence[CorpusRecord | Mapping[str, Any]],
        *,
        governance: DatasetGovernanceRecord,
    ) -> list[CorpusRecord]:
        """Ingest external dataset records enforcing DatasetGovernanceRecord + LicensePolicy + TRAIN split."""
        if not isinstance(governance, DatasetGovernanceRecord):
            raise ContractValidationError("governance must be a DatasetGovernanceRecord")
        self._validate_license(governance.license_id, context=f"governance:{governance.resource_id}")

        added: list[CorpusRecord] = []
        for idx, item in enumerate(records):
            if isinstance(item, CorpusRecord):
                rec = item
            elif isinstance(item, Mapping):
                raw_split = item.get("split_role", SplitRole.TRAIN)
                sp_role = raw_split if isinstance(raw_split, SplitRole) else SplitRole(str(raw_split))
                self._validate_training_split_role(sp_role, context=f"external:{governance.resource_id}[{idx}]")
                rec_lic = str(item.get("license_spdx") or governance.license_id)
                self._validate_license(rec_lic, context=f"external:{governance.resource_id}[{idx}]")
                rec = CorpusRecord.create(
                    record_id=str(item.get("record_id") or f"{governance.resource_id}_{idx:05d}"),
                    source_id=str(item.get("source_id") or f"{governance.provider}:{governance.resource_id}"),
                    license_spdx=rec_lic,
                    split_role=sp_role,
                    task_category=str(item["task_category"]),
                    generator_family=str(item["generator_family"]),
                    prompt=str(item["prompt"]),
                    completion=str(item["completion"]),
                    duplicate_group_id=item.get("duplicate_group_id"),
                    metadata=dict(item.get("metadata") or {}),
                )
            else:
                raise ContractValidationError(f"Unsupported external record type: {type(item).__name__}")
            self.add_record(rec)
            added.append(rec)

        self._source_records.append(governance)
        return added

    def deduplicate(
        self,
        records: Sequence[CorpusRecord] | None = None,
    ) -> tuple[list[CorpusRecord], dict[str, int]]:
        """Run exact hash dedup, compute_duplicate_groups grouping, and Jaccard near-dup filtering."""
        from amde.validation.split import compute_duplicate_groups

        raw_list = list(self._records if records is None else records)
        total_raw = len(raw_list)
        if total_raw == 0:
            return [], {
                "total_raw": 0,
                "duplicates_removed": 0,
                "near_duplicates_removed": 0,
                "kept": 0,
            }

        # Stage 1: Exact record_sha256 and normalized (prompt, completion) deduplication
        seen_rec_sha: set[str] = set()
        seen_norm_pair: set[str] = set()
        stage1: list[CorpusRecord] = []
        exact_removed = 0
        for rec in raw_list:
            pair_digest = sha256_canonical(
                {"p": _normalize_text(rec.prompt), "c": _normalize_text(rec.completion)}
            )
            if rec.record_sha256 in seen_rec_sha or pair_digest in seen_norm_pair:
                exact_removed += 1
                continue
            seen_rec_sha.add(rec.record_sha256)
            seen_norm_pair.add(pair_digest)
            stage1.append(rec)

        # Stage 2: Feature/embedding duplicate grouping via canonical amde.validation.split.compute_duplicate_groups
        X = _records_to_feature_matrix(stage1)
        feat_groups = compute_duplicate_groups(X)
        stage2: list[CorpusRecord] = []
        seen_feat_gid: dict[int, int] = {}
        for idx, rec in enumerate(stage1):
            fg = int(feat_groups[idx])
            if fg in seen_feat_gid:
                # Identical feature vector -> deterministic duplicate representative already kept
                exact_removed += 1
                continue
            seen_feat_gid[fg] = idx
            dg_id = rec.duplicate_group_id if rec.duplicate_group_id is not None else f"dg_{fg}"
            stage2.append(replace(rec, duplicate_group_id=dg_id))

        # Stage 3: Near-duplicate Jaccard filtering over token 3-grams + char 4-grams
        shingles_list: list[set[str]] = [_shingles_for_jaccard(r.prompt, r.completion) for r in stage2]
        inverted: dict[str, list[int]] = {}
        kept: list[CorpusRecord] = []
        near_removed = 0

        for idx, rec in enumerate(stage2):
            cur_sh = shingles_list[idx]
            cand_indices: set[int] = set()
            for sh in cur_sh:
                for prev_kept_idx in inverted.get(sh, ()):
                    cand_indices.add(prev_kept_idx)

            is_near_dup = False
            for prev_idx in cand_indices:
                prev_sh = shingles_list[prev_idx]
                inter = len(cur_sh & prev_sh)
                if inter == 0:
                    continue
                union = len(cur_sh) + len(prev_sh) - inter
                jacc = inter / float(max(1, union))
                if jacc >= self.near_dup_threshold:
                    is_near_dup = True
                    break

            if is_near_dup:
                near_removed += 1
                continue

            kept.append(rec)
            for sh in cur_sh:
                inverted.setdefault(sh, []).append(idx)

        stats = {
            "total_raw": total_raw,
            "duplicates_removed": exact_removed,
            "near_duplicates_removed": near_removed,
            "kept": len(kept),
        }
        return kept, stats

    def _collect_eval_prompts(self, extra_eval_prompts: Sequence[str] = ()) -> list[tuple[str, str]]:
        eval_items: list[tuple[str, str]] = []
        for task in build_default_amde_benchmark_suite().tasks:
            eval_items.append((f"default:{task.task_id}", task.prompt))
        for task in build_expanded_amde_benchmark_suite().tasks:
            eval_items.append((f"expanded:{task.task_id}", task.prompt))
        for idx, raw_p in enumerate(extra_eval_prompts):
            if isinstance(raw_p, str) and raw_p.strip():
                eval_items.append((f"extra:{idx}", raw_p))
        return eval_items

    def decontaminate_against_eval(
        self,
        records: Sequence[CorpusRecord] | None = None,
        *,
        extra_eval_prompts: Sequence[str] = (),
        raise_on_overlap: bool = False,
    ) -> tuple[list[CorpusRecord], DecontaminationReport]:
        """Remove any record matching normalized eval prompt SHA-256 or 8/13-gram overlap."""
        candidates = list(self._records if records is None else records)
        eval_items = self._collect_eval_prompts(extra_eval_prompts)

        eval_sha_to_id: dict[str, str] = {}
        eval_word_ngrams: dict[int, dict[str, str]] = {n: {} for n in self.ngram_sizes}
        eval_char_ngrams: dict[int, dict[str, str]] = {}
        min_tok_n = min(self.ngram_sizes)
        default_char_n = max(32, max(self.ngram_sizes) * 2)

        for eid, eprompt in eval_items:
            norm_e = _normalize_text(eprompt)
            if not norm_e:
                continue
            eval_sha_to_id[sha256_text(norm_e)] = eid
            toks = _tokenize_words(norm_e)
            for n in self.ngram_sizes:
                for ng in _word_ngrams(toks, n):
                    eval_word_ngrams[n].setdefault(ng, eid)
            # Character-level matching for long contiguous spans (default_char_n) or short (<min_tok_n token) prompts
            c_len = default_char_n if len(toks) >= min_tok_n else min(len(norm_e), default_char_n)
            if c_len >= max(13, min_tok_n):
                bucket = eval_char_ngrams.setdefault(c_len, {})
                for cng in _char_ngrams(norm_e, c_len):
                    bucket.setdefault(cng, eid)

        def _find_collision(rec: CorpusRecord) -> dict[str, Any] | None:
            norm_p = _normalize_text(rec.prompt)
            norm_c = _normalize_text(rec.completion)
            p_sha = sha256_text(norm_p)
            c_sha = sha256_text(norm_c)
            if rec.prompt_sha256 in eval_sha_to_id:
                return {
                    "record_id": rec.record_id,
                    "eval_task_id": eval_sha_to_id[rec.prompt_sha256],
                    "match_kind": "normalized_prompt_sha256",
                    "ngram_size": 0,
                }
            if p_sha in eval_sha_to_id:
                return {
                    "record_id": rec.record_id,
                    "eval_task_id": eval_sha_to_id[p_sha],
                    "match_kind": "normalized_prompt_sha256",
                    "ngram_size": 0,
                }
            if c_sha in eval_sha_to_id:
                return {
                    "record_id": rec.record_id,
                    "eval_task_id": eval_sha_to_id[c_sha],
                    "match_kind": "normalized_completion_sha256",
                    "ngram_size": 0,
                }

            combined_norm = f"{norm_p} {norm_c}".strip()
            toks_p = _tokenize_words(norm_p)
            toks_all = _tokenize_words(combined_norm)
            for n in sorted(self.ngram_sizes):
                lookup = eval_word_ngrams[n]
                for ng in _word_ngrams(toks_p, n) | _word_ngrams(toks_all, n):
                    if ng in lookup:
                        return {
                            "record_id": rec.record_id,
                            "eval_task_id": lookup[ng],
                            "match_kind": "token_ngram",
                            "ngram_size": n,
                        }
            for c_len, char_lookup in sorted(eval_char_ngrams.items()):
                for cng in _char_ngrams(norm_p, c_len) | _char_ngrams(combined_norm, c_len):
                    if cng in char_lookup:
                        return {
                            "record_id": rec.record_id,
                            "eval_task_id": char_lookup[cng],
                            "match_kind": "char_ngram",
                            "ngram_size": c_len,
                        }
            return None

        clean: list[CorpusRecord] = []
        removed_ids: list[str] = []
        details: list[dict[str, Any]] = []
        exact_hits = 0
        ngram_hits = 0

        for rec in candidates:
            hit = _find_collision(rec)
            if hit is not None:
                removed_ids.append(rec.record_id)
                if len(details) < 128:
                    details.append(hit)
                if hit["match_kind"].endswith("sha256"):
                    exact_hits += 1
                else:
                    ngram_hits += 1
                continue
            clean.append(rec)

        if raise_on_overlap and removed_ids:
            raise DataLeakageError(
                f"Eval decontamination detected {len(removed_ids)} overlapping records: {removed_ids[:10]}"
            )

        # Verify 0 overlaps remain in the clean corpus
        remaining_overlaps = sum(1 for rec in clean if _find_collision(rec) is not None)
        report = DecontaminationReport(
            corpus_id=self.corpus_id,
            total_checked=len(candidates),
            eval_prompt_count=len(eval_items),
            ngram_sizes=self.ngram_sizes,
            overlap_count=remaining_overlaps,
            removed_count=len(removed_ids),
            exact_hash_overlaps=exact_hits,
            ngram_overlaps=ngram_hits,
            removed_record_ids=tuple(removed_ids),
            overlap_details=tuple(details),
            passed=(remaining_overlaps == 0),
        )
        return clean, report

    def split_and_materialize(
        self,
        output_dir: str | Path,
        *,
        records: Sequence[CorpusRecord] | None = None,
        val_fraction: float = 0.15,
        heldout_fraction: float = 0.15,
        dedup_stats: Mapping[str, int] | None = None,
        decontam_report: DecontaminationReport | None = None,
        extra_eval_prompts: Sequence[str] = (),
        raise_on_overlap: bool = False,
    ) -> CorpusManifest:
        """Create deterministic family- and duplicate-group-isolated splits, audit leakage, and write atomically."""
        from amde.arena.datasets.leakage_audit import audit_split_leakage
        from amde.arena.datasets.splits import ArenaSplit
        from amde.validation.split import compute_duplicate_groups

        require_finite_float(val_fraction, "val_fraction", min_value=0.05, max_value=0.4)
        require_finite_float(heldout_fraction, "heldout_fraction", min_value=0.05, max_value=0.4)

        out_root = _validate_safe_output_path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        if records is None:
            deduped, stats = self.deduplicate()
            clean, rep = self.decontaminate_against_eval(
                deduped, extra_eval_prompts=extra_eval_prompts, raise_on_overlap=raise_on_overlap
            )
        else:
            clean = list(records)
            stats = dict(
                dedup_stats
                or {
                    "total_raw": len(clean),
                    "duplicates_removed": 0,
                    "near_duplicates_removed": 0,
                    "kept": len(clean),
                }
            )
            if decontam_report is None:
                clean, rep = self.decontaminate_against_eval(
                    clean, extra_eval_prompts=extra_eval_prompts, raise_on_overlap=raise_on_overlap
                )
            else:
                rep = decontam_report

        if rep.overlap_count != 0:
            raise DataLeakageError(f"Corpus still contains {rep.overlap_count} eval overlaps")
        n = len(clean)
        if n < 3:
            raise DataLeakageError(f"Need at least 3 clean records for 3-way isolated split, got {n}")

        # Connected components over (generator_family, duplicate_group_id, feature_dup_group)
        X = _records_to_feature_matrix(clean)
        feat_groups = compute_duplicate_groups(X)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        by_family: dict[str, int] = {}
        by_dupg: dict[str, int] = {}
        by_feat: dict[int, int] = {}
        for i, rec in enumerate(clean):
            if rec.generator_family in by_family:
                union(i, by_family[rec.generator_family])
            else:
                by_family[rec.generator_family] = i

            if rec.duplicate_group_id is not None:
                if rec.duplicate_group_id in by_dupg:
                    union(i, by_dupg[rec.duplicate_group_id])
                else:
                    by_dupg[rec.duplicate_group_id] = i

            fg = int(feat_groups[i])
            if fg in by_feat:
                union(i, by_feat[fg])
            else:
                by_feat[fg] = i

        comp_members: dict[int, list[int]] = {}
        for i in range(n):
            comp_members.setdefault(find(i), []).append(i)

        if len(comp_members) < 3:
            raise DataLeakageError(
                f"Cannot form isolated train/validation/heldout_test splits: only {len(comp_members)} "
                "disjoint (generator_family, duplicate_group_id) components"
            )

        # Deterministic component ordering via seeded SHA-256 of component key
        ordered_comps: list[tuple[str, int, list[int]]] = []
        for root_idx, idxs in comp_members.items():
            fams = sorted({clean[j].generator_family for j in idxs})
            comp_key = sha256_canonical({"seed": self.seed, "families": fams, "root": root_idx})
            ordered_comps.append((comp_key, root_idx, idxs))
        ordered_comps.sort(key=lambda item: item[0])

        target_val = max(1, int(round(n * val_fraction)))
        target_ho = max(1, int(round(n * heldout_fraction)))

        # Seeded deterministic allocation: reserve 1 component each for heldout_test and validation first
        # (preferring smaller components so train retains majority), then fill up to target counts.
        by_size = sorted(ordered_comps, key=lambda item: (len(item[2]), item[0]))
        heldout_comps: list[tuple[str, int, list[int]]] = [by_size[0]]
        val_comps: list[tuple[str, int, list[int]]] = [by_size[1]]
        assigned_roots = {by_size[0][1], by_size[1][1]}

        ho_count = len(by_size[0][2])
        val_count = len(by_size[1][2])
        train_comps: list[tuple[str, int, list[int]]] = []
        remaining = [c for c in ordered_comps if c[1] not in assigned_roots]

        for idx_rem, comp in enumerate(remaining):
            c_sz = len(comp[2])
            # Always leave at least 1 remaining component for train when train_comps is still empty.
            can_assign_away = len(train_comps) > 0 or (idx_rem < len(remaining) - 1)
            if can_assign_away and ho_count < target_ho:
                heldout_comps.append(comp)
                ho_count += c_sz
            elif can_assign_away and val_count < target_val:
                val_comps.append(comp)
                val_count += c_sz
            else:
                train_comps.append(comp)

        train_idx = sorted(i for _, _, idxs in train_comps for i in idxs)
        val_idx = sorted(i for _, _, idxs in val_comps for i in idxs)
        ho_idx = sorted(i for _, _, idxs in heldout_comps for i in idxs)
        if not train_idx or not val_idx or not ho_idx:
            raise DataLeakageError("Failed to allocate non-empty isolated train/validation/heldout_test splits")

        comp_id_arr = np.array([find(i) for i in range(n)], dtype=np.int64)
        arena_split = ArenaSplit(
            split_kind="grouped",
            seed=self.seed,
            train_idx=np.asarray(train_idx, dtype=np.int64),
            val_idx=np.asarray(val_idx, dtype=np.int64),
            test_idx=np.asarray(ho_idx, dtype=np.int64),
            groups=comp_id_arr,
        )
        audit_res = audit_split_leakage(X, arena_split)
        if not audit_res.passed:
            raise DataLeakageError(f"Split leakage audit failed: {'; '.join(audit_res.violations)}")

        # Explicit pairwise checks for train/val, train/heldout, val/heldout across family, dup_group, feat_group
        splits_idx = {"train": train_idx, "validation": val_idx, "heldout_test": ho_idx}
        fam_sets = {k: {clean[i].generator_family for i in idxs} for k, idxs in splits_idx.items()}
        dg_sets = {
            k: {clean[i].duplicate_group_id for i in idxs if clean[i].duplicate_group_id is not None}
            for k, idxs in splits_idx.items()
        }
        fg_sets = {k: {int(feat_groups[i]) for i in idxs} for k, idxs in splits_idx.items()}
        for a, b in (("train", "validation"), ("train", "heldout_test"), ("validation", "heldout_test")):
            if fam_sets[a] & fam_sets[b]:
                raise DataLeakageError(f"generator_family crossed {a}/{b}: {sorted(fam_sets[a] & fam_sets[b])}")
            if dg_sets[a] & dg_sets[b]:
                raise DataLeakageError(f"duplicate_group_id crossed {a}/{b}: {sorted(dg_sets[a] & dg_sets[b])}")
            if fg_sets[a] & fg_sets[b]:
                raise DataLeakageError(f"feature duplicate group crossed {a}/{b}")

        # Materialize JSONL files atomically
        split_records = {
            "train": [clean[i] for i in train_idx],
            "validation": [replace(clean[i], split_role=SplitRole.VALIDATION) for i in val_idx],
            "heldout_test": [replace(clean[i], split_role=SplitRole.SEALED_HOLDOUT) for i in ho_idx],
        }
        split_counts: dict[str, int] = {}
        split_sha256: dict[str, str] = {}
        for s_name in ("train", "validation", "heldout_test"):
            recs = split_records[s_name]
            lines = "".join(strict_canonical_json(r.to_dict()) + "\n" for r in recs)
            file_sha = _atomic_write_text(out_root / f"{s_name}.jsonl", lines)
            split_counts[s_name] = len(recs)
            split_sha256[s_name] = file_sha

        lic_pol_hash = self.license_policy.content_hash()
        src_tuple = tuple(self._source_records)
        created_at = utc_now_iso()
        manifest_body = {
            "corpus_id": self.corpus_id,
            "license_policy_hash": lic_pol_hash,
            "total_raw": int(stats["total_raw"]),
            "total_kept": len(clean),
            "duplicates_removed": int(stats["duplicates_removed"]),
            "near_duplicates_removed": int(stats["near_duplicates_removed"]),
            "decontaminated_removed": int(rep.removed_count),
            "decontamination_ngrams": list(self.ngram_sizes),
            "overlap_count": int(rep.overlap_count),
            "leakage_audit_passed": True,
            "split_counts": split_counts,
            "split_sha256": split_sha256,
            "source_records": [s.to_dict() for s in src_tuple],
            "created_at": created_at,
        }
        manifest_sha = sha256_canonical(manifest_body)
        manifest = CorpusManifest(
            corpus_id=self.corpus_id,
            license_policy_hash=lic_pol_hash,
            total_raw=int(stats["total_raw"]),
            total_kept=len(clean),
            duplicates_removed=int(stats["duplicates_removed"]),
            near_duplicates_removed=int(stats["near_duplicates_removed"]),
            decontamination_ngrams=self.ngram_sizes,
            overlap_count=int(rep.overlap_count),
            leakage_audit_passed=True,
            split_counts=split_counts,
            split_sha256=split_sha256,
            source_records=src_tuple,
            manifest_sha256=manifest_sha,
            created_at=created_at,
            decontaminated_removed=int(rep.removed_count),
        )
        _atomic_write_text(out_root / "corpus_manifest.json", strict_canonical_json(manifest.to_dict()) + "\n")
        return manifest

    def build(
        self,
        output_dir: str | Path,
        *,
        val_fraction: float = 0.15,
        heldout_fraction: float = 0.15,
        extra_eval_prompts: Sequence[str] = (),
        raise_on_overlap: bool = False,
    ) -> CorpusManifest:
        """Execute full dedup -> decontamination -> split_and_materialize pipeline."""
        deduped, stats = self.deduplicate()
        clean, rep = self.decontaminate_against_eval(
            deduped, extra_eval_prompts=extra_eval_prompts, raise_on_overlap=raise_on_overlap
        )
        return self.split_and_materialize(
            output_dir,
            records=clean,
            val_fraction=val_fraction,
            heldout_fraction=heldout_fraction,
            dedup_stats=stats,
            decontam_report=rep,
            extra_eval_prompts=extra_eval_prompts,
            raise_on_overlap=raise_on_overlap,
        )


def build_amde_corpus_from_sources(
    output_dir: str | Path,
    *,
    corpus_id: str = "amde-corpus-v1",
    license_policy: LicensePolicy | None = None,
    seed: int = 42,
    include_seed_records: bool = True,
    count_per_category: int = 4,
    knowledge_store: ContinualKnowledgeStore | None = None,
    knowledge_entries: Sequence[KnowledgeEntry] = (),
    failure_atlas: FailureAtlas | None = None,
    failure_records: Sequence[FailureRecord | Mapping[str, Any]] = (),
    external_sources: Sequence[tuple[DatasetGovernanceRecord, Sequence[CorpusRecord | Mapping[str, Any]]]] = (),
    extra_eval_prompts: Sequence[str] = (),
    raise_on_overlap: bool = False,
    val_fraction: float = 0.15,
    heldout_fraction: float = 0.15,
) -> CorpusManifest:
    """High-level helper building a clean, decontaminated, split-isolated AMDE corpus from all sources."""
    builder = CorpusBuilder(corpus_id=corpus_id, license_policy=license_policy, seed=seed)
    if include_seed_records:
        builder.add_seed_records(count_per_category=count_per_category)
    if knowledge_store is not None:
        builder.ingest_knowledge_entries(knowledge_store)
    if knowledge_entries:
        builder.ingest_knowledge_entries(knowledge_entries)
    if failure_atlas is not None:
        builder.ingest_failure_atlas(failure_atlas)
    if failure_records:
        builder.ingest_failure_atlas(failure_records)
    for governance, recs in external_sources:
        builder.ingest_external_records(recs, governance=governance)
    return builder.build(
        output_dir,
        val_fraction=val_fraction,
        heldout_fraction=heldout_fraction,
        extra_eval_prompts=extra_eval_prompts,
        raise_on_overlap=raise_on_overlap,
    )
