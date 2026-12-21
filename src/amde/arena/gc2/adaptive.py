"""Pre-registered Adaptive Benchmark Controller (information per unit compute)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .protocol import CampaignStage


SCHEDULER_VERSION = "2.2.0-neutral-balanced-latin"
TIER_ORDER: dict[str, int] = {"small": 0, "medium": 1, "large": 2}
DEFAULT_TIER_BUDGET_S: dict[str, int] = {"small": 60, "medium": 180, "large": 300}


VALID_SPLIT_KINDS: frozenset[str] = frozenset({"iid", "temporal", "grouped", "shift"})
CATEGORY_TO_SPLIT_KIND: Mapping[str, str] = MappingProxyType(
    {
        "iid_classification": "iid",
        "iid_regression": "iid",
        "temporal_generalization": "temporal",
        "grouped_generalization": "grouped",
        "distribution_shift": "shift",
    }
)


class InvalidSplitKindError(ValueError):
    """Raised when a dataset or task split_kind/category is missing, unrecognized, or contradictory."""


def _dataset_tier(ds: Mapping[str, Any]) -> str:
    return str(ds.get("tier") or ds.get("budget_tier") or "medium")


def derive_split_kind(ds: Mapping[str, Any]) -> str:
    """Strictly derive and validate canonical split_kind against the allowed GC2 taxonomy.

    Never silently defaults missing, empty, or unrecognized categories to 'iid'.
    Raises InvalidSplitKindError on missing, unknown, or contradictory values.
    """
    raw_explicit = ds.get("split_kind")
    explicit = str(raw_explicit).strip().lower() if raw_explicit is not None else ""
    raw_cat = ds.get("category")
    cat = str(raw_cat).strip().lower() if raw_cat is not None else ""

    if explicit and explicit not in VALID_SPLIT_KINDS:
        raise InvalidSplitKindError(
            f"Unsupported explicit split_kind {raw_explicit!r}; expected one of {sorted(VALID_SPLIT_KINDS)}."
        )

    cat_derived: str | None = None
    if cat:
        if cat not in CATEGORY_TO_SPLIT_KIND:
            raise InvalidSplitKindError(
                f"Unsupported dataset category {raw_cat!r}; expected one of {sorted(CATEGORY_TO_SPLIT_KIND)}."
            )
        cat_derived = CATEGORY_TO_SPLIT_KIND[cat]

    if explicit and cat_derived is not None and explicit != cat_derived:
        raise InvalidSplitKindError(
            f"Contradictory split_kind {explicit!r} for dataset category {cat!r} (expected {cat_derived!r})."
        )

    if explicit:
        return explicit
    if cat_derived is not None:
        return cat_derived
    raise InvalidSplitKindError(
        "Missing or empty both split_kind and category; refusing silent fallback to 'iid'."
    )


def _canonical_hash_permutation(campaign_id: str, scope: str, canonical_entrant_ids: Sequence[str]) -> list[int]:
    """Return a deterministic SHA-256 bijection over 0..N-1 independent of caller list order."""
    ordered = sorted(str(eid) for eid in canonical_entrant_ids)
    return sorted(
        range(len(ordered)),
        key=lambda idx: (
            hashlib.sha256(f"{campaign_id}:{scope}:{ordered[idx]}".encode("utf-8")).hexdigest(),
            ordered[idx],
        ),
    )


@dataclass(frozen=True)
class ScheduledJob:
    order_index: int
    stage: str
    dataset_id: str
    task_type: str
    category: str
    tier: str
    seed: int
    entrant_id: str
    budget_s: int
    container_image: str
    cohort_id: str = ""
    cohort_index: int = 0
    cohort_position: int = 0
    condition_id: str = ""
    replay_case_id: str = ""
    primary_metric: str = ""
    split_kind: str = ""


class AdaptiveBenchmarkController:
    """Orders execution neutrally without biasing official comparisons.

    Invariants enforced:
    1. Every entrant receives the exact same dataset x seed multiset in official stages.
    2. Every entrant receives the exact same per-dataset compute budget tier.
    3. Entrants are canonicalized by ``entrant_id`` so competitor registry document
       order never alters execution positions.
    4. Cohorts use SHA-256 block-cyclic Latin permutations so every eligible entrant
       rotates across positions 1..N with max-min position count difference <= 1 per
       stage (0 when cohorts % N == 0) and <= 1 across the full campaign.
    5. Policy is frozen prior to Stage B confirmatory scoring.
    """

    scheduler_version: str = SCHEDULER_VERSION

    def __init__(self, *, campaign_id: str, tier_budgets_s: Mapping[str, int] | None = None) -> None:
        self.campaign_id = str(campaign_id)
        self.tier_budgets_s = dict(tier_budgets_s or DEFAULT_TIER_BUDGET_S)
        self.frozen_confirmatory: bool = False
        self.decision_log: list[dict[str, Any]] = []

    def freeze_confirmatory_policy(self) -> None:
        """Lock adaptive policy before Stage B confirmatory evaluation begins."""
        self.tier_budgets_s = MappingProxyType(dict(self.tier_budgets_s))  # type: ignore[assignment]
        self.frozen_confirmatory = True
        self.decision_log.append(
            {
                "action": "FREEZE_CONFIRMATORY_POLICY",
                "campaign_id": self.campaign_id,
                "tier_budgets_s": dict(self.tier_budgets_s),
            }
        )

    def _cohort_entrant_order(
        self,
        *,
        stage_key: str,
        cohort_idx: int,
        total_cohorts: int,
        canonical_entrants: Sequence[Mapping[str, Any]],
        remainder_offset: int = 0,
        container_batching: bool = False,
    ) -> list[Mapping[str, Any]]:
        """Compute balanced Latin position permutation for cohort ``cohort_idx``."""
        n = len(canonical_entrants)
        if n == 0:
            return []
        entrant_ids = [str(e["entrant_id"]) for e in canonical_entrants]
        full_cohorts = (total_cohorts // n) * n
        if cohort_idx < full_cohorts:
            block_idx = cohort_idx // n
            in_block = cohort_idx % n
            base_perm = _canonical_hash_permutation(self.campaign_id, f"{stage_key}:block:{block_idx}", entrant_ids)
        else:
            rem_local = cohort_idx - full_cohorts
            in_block = (remainder_offset + rem_local) % n
            base_perm = _canonical_hash_permutation(self.campaign_id, "global_remainder:cycle", entrant_ids)

        ordered = [canonical_entrants[base_perm[(pos + in_block) % n]] for pos in range(n)]
        if container_batching:
            unique_images = {str(e.get("container_image_spec", "default")) for e in ordered}
            if len(unique_images) < len(ordered):
                image_first_rank: dict[str, int] = {}
                for rank_pos, ent in enumerate(ordered):
                    img = str(ent.get("container_image_spec", "default"))
                    if img not in image_first_rank:
                        image_first_rank[img] = rank_pos
                ordered.sort(key=lambda ent: image_first_rank[str(ent.get("container_image_spec", "default"))])
        return ordered

    def plan_stage_schedule(
        self,
        *,
        stage: CampaignStage | str,
        datasets: Sequence[Mapping[str, Any]],
        seeds: Sequence[int],
        entrants: Sequence[Mapping[str, Any]],
        container_batching: bool = False,
        start_order_index: int = 1,
        cohort_start_index: int = 0,
        remainder_offset: int = 0,
    ) -> list[ScheduledJob]:
        """Plan deterministic, stratified, balanced-rotation job schedule for a stage."""
        st = CampaignStage(stage)
        if st == CampaignStage.CONFIRMATORY and not self.frozen_confirmatory:
            self.freeze_confirmatory_policy()

        # Stratify datasets small -> medium -> large to surface compatibility crashes early
        ordered_ds = sorted(
            datasets,
            key=lambda d: (TIER_ORDER.get(_dataset_tier(d), 1), str(d["dataset_id"])),
        )
        ordered_seeds = sorted(int(s) for s in seeds)
        # Canonicalize entrant ordering independently of raw registry document order
        sorted_entrants = sorted(entrants, key=lambda e: str(e["entrant_id"]))

        cohorts: list[tuple[Mapping[str, Any], int]] = [
            (ds, seed) for ds in ordered_ds for seed in ordered_seeds
        ]
        total_cohorts = len(cohorts)
        jobs: list[ScheduledJob] = []
        idx = int(start_order_index) - 1

        for local_c, (ds, seed) in enumerate(cohorts):
            ds_id = str(ds["dataset_id"])
            tier = _dataset_tier(ds)
            budget_s = int(ds.get("budget_s") or self.tier_budgets_s.get(tier, 180))
            cohort_id = f"{st.value}:{ds_id}:s{seed}"
            permuted = self._cohort_entrant_order(
                stage_key=st.value,
                cohort_idx=local_c,
                total_cohorts=total_cohorts,
                canonical_entrants=sorted_entrants,
                remainder_offset=remainder_offset,
                container_batching=container_batching,
            )
            for pos_zero, ent in enumerate(permuted):
                idx += 1
                jobs.append(
                    ScheduledJob(
                        order_index=idx,
                        stage=st.value,
                        dataset_id=ds_id,
                        task_type=str(ds.get("task_type", "binary")),
                        category=str(ds.get("category", "iid_classification")),
                        tier=tier,
                        seed=int(seed),
                        entrant_id=str(ent["entrant_id"]),
                        budget_s=budget_s,
                        container_image=str(ent.get("container_image_spec", "default")),
                        cohort_id=cohort_id,
                        cohort_index=cohort_start_index + local_c,
                        cohort_position=pos_zero + 1,
                        primary_metric=str(ds.get("primary_metric", "")),
                        split_kind=derive_split_kind(ds),
                    )
                )

        self.decision_log.append(
            {
                "action": "PLAN_STAGE_SCHEDULE",
                "scheduler_version": self.scheduler_version,
                "stage": st.value,
                "n_datasets": len(ordered_ds),
                "n_seeds": len(ordered_seeds),
                "n_cohorts": total_cohorts,
                "n_entrants": len(sorted_entrants),
                "total_jobs": len(jobs),
                "container_batching": container_batching,
                "policy_frozen": self.frozen_confirmatory,
            }
        )
        return jobs

    def plan_cohort_list_schedule(
        self,
        *,
        stage_key: str,
        cohorts: Sequence[Mapping[str, Any]],
        entrants: Sequence[Mapping[str, Any]],
        start_order_index: int = 1,
        cohort_start_index: int = 0,
        remainder_offset: int = 0,
    ) -> list[ScheduledJob]:
        """Plan deterministic balanced-rotation schedule over explicit cohorts (e.g. Stage C/D)."""
        sorted_entrants = sorted(entrants, key=lambda e: str(e["entrant_id"]))
        total_cohorts = len(cohorts)
        jobs: list[ScheduledJob] = []
        idx = int(start_order_index) - 1

        for local_c, coh in enumerate(cohorts):
            ds = coh["dataset"]
            ds_id = str(ds["dataset_id"])
            tier = _dataset_tier(ds)
            budget_s = int(coh.get("budget_s") or ds.get("budget_s") or self.tier_budgets_s.get(tier, 180))
            seed = int(coh["seed"])
            cohort_id = str(coh["cohort_id"])
            permuted = self._cohort_entrant_order(
                stage_key=stage_key,
                cohort_idx=local_c,
                total_cohorts=total_cohorts,
                canonical_entrants=sorted_entrants,
                remainder_offset=remainder_offset,
                container_batching=False,
            )
            for pos_zero, ent in enumerate(permuted):
                idx += 1
                jobs.append(
                    ScheduledJob(
                        order_index=idx,
                        stage=stage_key,
                        dataset_id=ds_id,
                        task_type=str(ds.get("task_type", "binary")),
                        category=str(ds.get("category", "iid_classification")),
                        tier=tier,
                        seed=seed,
                        entrant_id=str(ent["entrant_id"]),
                        budget_s=budget_s,
                        container_image=str(ent.get("container_image_spec", "default")),
                        cohort_id=cohort_id,
                        cohort_index=cohort_start_index + local_c,
                        cohort_position=pos_zero + 1,
                        condition_id=str(coh.get("condition_id", "")),
                        replay_case_id=str(coh.get("replay_case_id", "")),
                        primary_metric=str(ds.get("primary_metric", "")),
                        split_kind=derive_split_kind(ds),
                    )
                )

        self.decision_log.append(
            {
                "action": "PLAN_COHORT_LIST_SCHEDULE",
                "scheduler_version": self.scheduler_version,
                "stage": stage_key,
                "n_cohorts": total_cohorts,
                "n_entrants": len(sorted_entrants),
                "total_jobs": len(jobs),
            }
        )
        return jobs

    @staticmethod
    def compute_schedule_digest(jobs: Sequence[ScheduledJob | Mapping[str, Any]]) -> str:
        """Compute canonical SHA-256 digest of the ordered frozen schedule."""
        canonical_rows: list[dict[str, Any]] = []
        for job in sorted(
            jobs,
            key=lambda j: int(j["order_index"] if isinstance(j, Mapping) else j.order_index),
        ):
            if isinstance(job, Mapping):
                canonical_rows.append(
                    {
                        "order_index": int(job["order_index"]),
                        "stage": str(job["stage"]),
                        "cohort_id": str(job.get("cohort_id") or ""),
                        "cohort_position": int(job.get("cohort_position") or 0),
                        "dataset_id": str(job["dataset_id"]),
                        "seed": int(job["seed"]),
                        "entrant_id": str(job["entrant_id"]),
                        "tier": str(job.get("tier") or ""),
                        "budget_s": int(job["budget_s"]),
                    }
                )
            else:
                canonical_rows.append(
                    {
                        "order_index": int(job.order_index),
                        "stage": str(job.stage),
                        "cohort_id": str(job.cohort_id),
                        "cohort_position": int(job.cohort_position),
                        "dataset_id": str(job.dataset_id),
                        "seed": int(job.seed),
                        "entrant_id": str(job.entrant_id),
                        "tier": str(job.tier),
                        "budget_s": int(job.budget_s),
                    }
                )
        payload = json.dumps(canonical_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def compute_task_manifest_digest(tasks: Sequence[Mapping[str, Any]]) -> str:
        """Compute canonical SHA-256 digest over all immutable normalized task definitions."""
        canonical_rows: list[dict[str, Any]] = []
        for task in sorted(tasks, key=lambda t: int(t["order_index"])):
            digest = task.get("approved_image_digest")
            canonical_rows.append(
                {
                    "approved_image_digest": "" if digest is None else str(digest).lower(),
                    "budget_s": int(task["budget_s"]),
                    "category": str(task.get("category") or "iid_classification"),
                    "cohort_id": str(task.get("cohort_id") or ""),
                    "cohort_position": int(task.get("cohort_position") or 0),
                    "dataset_id": str(task["dataset_id"]),
                    "entrant_id": str(task["entrant_id"]),
                    "order_index": int(task["order_index"]),
                    "primary_metric": str(task.get("primary_metric") or "roc_auc"),
                    "seed": int(task["seed"]),
                    "shard_id": int(task.get("shard_id") if task.get("shard_id") is not None else 0),
                    "split_kind": str(task.get("split_kind") or "iid"),
                    "stage": str(task["stage"]),
                    "task_id": str(task["task_id"]),
                    "task_type": str(task.get("task_type") or ""),
                    "tier": str(task.get("tier") or "small"),
                }
            )
        payload = json.dumps(canonical_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def summarize_position_balance(jobs: Sequence[ScheduledJob | Mapping[str, Any]]) -> dict[str, Any]:
        """Compute per-entrant position frequency histograms across cohorts in ``jobs``."""
        cohorts: dict[str, list[ScheduledJob | Mapping[str, Any]]] = {}
        entrant_set: set[str] = set()
        for seq_idx, job in enumerate(jobs):
            eid = str(job["entrant_id"] if isinstance(job, Mapping) else job.entrant_id)
            entrant_set.add(eid)
            coh = (
                str(job.get("cohort_id") or "")
                if isinstance(job, Mapping)
                else str(job.cohort_id or "")
            )
            if not coh:
                stage = str(job["stage"] if isinstance(job, Mapping) else job.stage)
                ds_id = str(job["dataset_id"] if isinstance(job, Mapping) else job.dataset_id)
                seed = int(job["seed"] if isinstance(job, Mapping) else job.seed)
                coh = f"{stage}:{ds_id}:s{seed}"
            cohorts.setdefault(coh, []).append(job)

        entrants = sorted(entrant_set)
        n_entrants = len(entrants)
        pos_counts: dict[str, dict[int, int]] = {
            eid: {p: 0 for p in range(1, n_entrants + 1)} for eid in entrants
        }
        incomplete_cohorts: list[str] = []
        for coh_id, members in cohorts.items():
            ordered = sorted(
                members,
                key=lambda j: int(j["order_index"] if isinstance(j, Mapping) else j.order_index),
            )
            seen = [str(j["entrant_id"] if isinstance(j, Mapping) else j.entrant_id) for j in ordered]
            if len(seen) != n_entrants or set(seen) != entrant_set:
                incomplete_cohorts.append(coh_id)
            for pos_idx, eid in enumerate(seen, start=1):
                if pos_idx in pos_counts[eid]:
                    pos_counts[eid][pos_idx] += 1

        max_diff_by_entrant: dict[str, int] = {}
        max_diff_overall = 0
        for eid, counts in pos_counts.items():
            vals = list(counts.values()) or [0]
            diff = max(vals) - min(vals)
            max_diff_by_entrant[eid] = diff
            if diff > max_diff_overall:
                max_diff_overall = diff

        return {
            "total_cohorts": len(cohorts),
            "entrants": entrants,
            "incomplete_cohorts": incomplete_cohorts,
            "position_counts": {eid: {str(k): v for k, v in cnt.items()} for eid, cnt in pos_counts.items()},
            "max_min_diff_by_entrant": max_diff_by_entrant,
            "max_min_diff_overall": max_diff_overall,
            "balanced": len(incomplete_cohorts) == 0 and max_diff_overall <= 1,
        }

    @staticmethod
    def verify_fairness_invariants(
        jobs: Sequence[ScheduledJob],
        *,
        require_position_balance: bool = True,
    ) -> dict[str, Any]:
        """Verify dataset/seed/budget multiset parity, order monotonicity, and positional balance."""
        by_entrant: dict[str, Counter[tuple[str, str, int, int]]] = {}
        order_indices: list[int] = []
        for job in jobs:
            order_indices.append(int(job.order_index))
            c = by_entrant.setdefault(job.entrant_id, Counter())
            c[(job.stage, job.dataset_id, int(job.seed), int(job.budget_s))] += 1

        if not by_entrant:
            return {"fair": True, "entrants": 0, "tasks_per_entrant": 0, "balanced": True}

        if len(set(order_indices)) != len(order_indices) or sorted(order_indices) != order_indices:
            raise ValueError("Fairness invariant violated: order_index must be strictly increasing and unique.")

        reference_ent, reference_counter = next(iter(by_entrant.items()))
        mismatches: list[str] = []
        for eid, counter in by_entrant.items():
            if counter != reference_counter:
                mismatches.append(f"{eid} differs from {reference_ent}")
        if mismatches:
            raise ValueError(f"Fairness invariant violated: {mismatches}")

        balance = AdaptiveBenchmarkController.summarize_position_balance(jobs)
        if require_position_balance and not balance["balanced"]:
            raise ValueError(
                f"Positional balance invariant violated: incomplete={balance['incomplete_cohorts']} "
                f"max_min_diff={balance['max_min_diff_overall']}"
            )

        return {
            "fair": True,
            "entrants": len(by_entrant),
            "tasks_per_entrant": sum(reference_counter.values()),
            "balanced": balance["balanced"],
            "total_cohorts": balance["total_cohorts"],
            "max_min_diff_overall": balance["max_min_diff_overall"],
            "position_counts": balance["position_counts"],
            "schedule_sha256": AdaptiveBenchmarkController.compute_schedule_digest(jobs),
        }
