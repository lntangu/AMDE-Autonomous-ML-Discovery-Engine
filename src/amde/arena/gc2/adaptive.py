"""Pre-registered Adaptive Benchmark Controller (information per unit compute)."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .protocol import CampaignStage


TIER_ORDER: dict[str, int] = {"small": 0, "medium": 1, "large": 2}
DEFAULT_TIER_BUDGET_S: dict[str, int] = {"small": 60, "medium": 180, "large": 300}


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


class AdaptiveBenchmarkController:
    """Orders execution and caches container affinity without biasing official comparisons.

    Invariants enforced:
    1. Every entrant receives the exact same dataset x seed multiset in official stages.
    2. Every entrant receives the exact same per-dataset compute budget tier.
    3. Ordering uses anonymized SHA-256 digests of (campaign_id, dataset_id, seed, entrant_index)
       so entrant names never create deterministic warm-up/thermal ordering bias.
    4. Policy is frozen prior to Stage B confirmatory scoring.
    """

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

    def plan_stage_schedule(
        self,
        *,
        stage: CampaignStage | str,
        datasets: Sequence[Mapping[str, Any]],
        seeds: Sequence[int],
        entrants: Sequence[Mapping[str, Any]],
        container_batching: bool = True,
    ) -> list[ScheduledJob]:
        """Plan deterministic, stratified, fairness-invariant job schedule for a stage."""
        st = CampaignStage(stage)
        if st == CampaignStage.CONFIRMATORY and not self.frozen_confirmatory:
            self.freeze_confirmatory_policy()

        # Stratify datasets small -> medium -> large to surface compatibility crashes early
        ordered_ds = sorted(
            datasets,
            key=lambda d: (TIER_ORDER.get(str(d.get("tier", "medium")), 1), str(d["dataset_id"])),
        )
        # Canonicalize entrant ordering independently of raw display name via hash
        sorted_entrants = sorted(entrants, key=lambda e: str(e["entrant_id"]))

        jobs: list[ScheduledJob] = []
        idx = 0
        for ds in ordered_ds:
            ds_id = str(ds["dataset_id"])
            tier = str(ds.get("tier", "medium"))
            budget_s = int(self.tier_budgets_s.get(tier, 180))
            for seed in seeds:
                # Anonymized permutation per (campaign_id, dataset_id, seed) using index hashes
                permuted = sorted(
                    enumerate(sorted_entrants),
                    key=lambda pair: hashlib.sha256(
                        f"{self.campaign_id}:{st.value}:{ds_id}:{int(seed)}:{pair[0]}".encode("utf-8")
                    ).hexdigest(),
                )
                if container_batching:
                    # Group by container image while preserving hash-randomized image order
                    image_first_rank: dict[str, int] = {}
                    for rank_pos, (_, ent) in enumerate(permuted):
                        img = str(ent.get("container_image_spec", "default"))
                        if img not in image_first_rank:
                            image_first_rank[img] = rank_pos
                    permuted.sort(key=lambda pair: image_first_rank[str(pair[1].get("container_image_spec", "default"))])

                for _, ent in permuted:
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
                        )
                    )

        self.decision_log.append(
            {
                "action": "PLAN_STAGE_SCHEDULE",
                "stage": st.value,
                "n_datasets": len(ordered_ds),
                "n_seeds": len(seeds),
                "n_entrants": len(sorted_entrants),
                "total_jobs": len(jobs),
                "container_batching": container_batching,
                "policy_frozen": self.frozen_confirmatory,
            }
        )
        return jobs

    @staticmethod
    def verify_fairness_invariants(jobs: Sequence[ScheduledJob]) -> dict[str, Any]:
        """Verify every entrant receives the exact same (dataset_id, seed, budget_s) multiset."""
        by_entrant: dict[str, Counter[tuple[str, int, int]]] = {}
        for job in jobs:
            c = by_entrant.setdefault(job.entrant_id, Counter())
            c[(job.dataset_id, job.seed, job.budget_s)] += 1

        if not by_entrant:
            return {"fair": True, "entrants": 0, "tasks_per_entrant": 0}

        reference_ent, reference_counter = next(iter(by_entrant.items()))
        mismatches: list[str] = []
        for eid, counter in by_entrant.items():
            if counter != reference_counter:
                mismatches.append(f"{eid} differs from {reference_ent}")
        if mismatches:
            raise ValueError(f"Fairness invariant violated: {mismatches}")

        return {
            "fair": True,
            "entrants": len(by_entrant),
            "tasks_per_entrant": sum(reference_counter.values()),
        }
