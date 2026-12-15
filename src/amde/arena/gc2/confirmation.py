"""Independent Phase-2 confirmation evaluator for AMDE GC2 One-Day Championship."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import mean, median
from typing import Any, Callable, Mapping, Sequence

from amde.research.statistics import paired_sign_flip

from .one_day_protocol import (
    ONE_DAY_ALPHA_CONF,
    ONE_DAY_COMPOSITE_WEIGHTS,
    ONE_DAY_MAX_COMPLETION_DEFICIT,
    ONE_DAY_MIN_COMPLETION_RATE,
    ONE_DAY_MIN_CONFIRMATION_DATASETS,
    ONE_DAY_MIN_PAIRED_COVERAGE,
    ONE_DAY_ROPE_DELTA,
    OneDayVerdict,
)
from .protocol import CampaignStage, FailureClass, RecordOutcomeKind
from .sequential_bai import _classify_outcome, betting_confidence_sequence


_VALID_STAGES: frozenset[str] = frozenset(s.value for s in CampaignStage)
_NON_IID_CATEGORIES: frozenset[str] = frozenset(
    {"temporal", "grouped", "shift", "temporal_generalization", "grouped_generalization", "distribution_shift"}
)


def _extract_skill(rec: Mapping[str, Any]) -> float | None:
    raw = rec.get("skill_score")
    if raw is None:
        raw = rec.get("score")
    if raw is None or isinstance(raw, bool):
        return None
    val = float(raw)
    if not math.isfinite(val):
        return None
    return float(min(1.0, max(-1.0, val)))


def _compute_eff_score(rec: Mapping[str, Any]) -> float | None:
    sk = _extract_skill(rec)
    if sk is None:
        return None
    raw_t = rec.get("train_time_s", 1.0)
    raw_b = rec.get("budget_s", 60.0)
    t = max(0.01, float(raw_t if raw_t is not None else 1.0))
    b = max(1.0, float(raw_b if raw_b is not None else 60.0))
    speed_bonus = max(0.0, 1.0 - t / b)
    return round(0.7 * max(0.0, sk) + 0.3 * speed_bonus, 6)


def _is_non_iid_record(rec: Mapping[str, Any]) -> bool:
    if str(rec.get("split_kind", "")).strip().lower() in _NON_IID_CATEGORIES:
        return True
    if str(rec.get("category", "")).strip().lower() in _NON_IID_CATEGORIES:
        return True
    if str(rec.get("track_scope", "")).strip().lower() == "beyond_iid":
        return True
    return False


def _rank_board_lightweight(
    records: Sequence[Mapping[str, Any]],
    *,
    all_entrants: Sequence[str],
    score_extractor: Callable[[Mapping[str, Any]], float | None],
    phase1_survivors_set: set[str] | None = None,
    score_failures_with_extractor: bool = False,
) -> dict[str, Any]:
    """Rank all entrants without scipy/sklearn dependencies, preserving zero disappearance."""
    entrants = list(all_entrants)
    if not entrants:
        return {"standings": [], "n_datasets": 0, "ds_means_per_ent": {}, "ds_cons_means_per_ent": {}}

    all_datasets = sorted({str(r["dataset_id"]) for r in records if r.get("dataset_id") is not None})
    valid_by_ds_ent: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    cons_by_ds_ent: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    fail_by_ds_ent: dict[str, set[str]] = defaultdict(set)
    infra_only_by_ds_ent: dict[str, set[str]] = defaultdict(set)

    valid_counts: dict[str, int] = defaultdict(int)
    entrant_fail_counts: dict[str, int] = defaultdict(int)
    infra_invalid_counts: dict[str, int] = defaultdict(int)
    total_counts: dict[str, int] = defaultdict(int)
    failure_breakdown: dict[str, Counter[str]] = defaultdict(Counter)
    wall_times: dict[str, list[float]] = defaultdict(list)

    for r in records:
        ent = str(r["entrant_id"])
        ds = str(r["dataset_id"])
        outcome, fclass = _classify_outcome(r)
        total_counts[ent] += 1

        if outcome == RecordOutcomeKind.INFRA_INVALID:
            infra_invalid_counts[ent] += 1
            failure_breakdown[ent][fclass] += 1
            infra_only_by_ds_ent[ds].add(ent)
            continue

        if outcome == RecordOutcomeKind.VALID:
            val = score_extractor(r)
            if val is not None and math.isfinite(float(val)):
                fval = float(val)
                valid_counts[ent] += 1
                valid_by_ds_ent[ds][ent].append(fval)
                cons_by_ds_ent[ds][ent].append(fval)
                wt = r.get("train_time_s")
                if isinstance(wt, (int, float)) and not isinstance(wt, bool) and float(wt) >= 0.0:
                    wall_times[ent].append(float(wt))
            else:
                entrant_fail_counts[ent] += 1
                failure_breakdown[ent][FailureClass.INVALID_ARTIFACT.value] += 1
                fail_by_ds_ent[ds].add(ent)
                cons_by_ds_ent[ds][ent].append(-1.0)
        else:
            entrant_fail_counts[ent] += 1
            failure_breakdown[ent][fclass] += 1
            if score_failures_with_extractor:
                fval = score_extractor(r)
                if fval is not None and math.isfinite(float(fval)):
                    valid_by_ds_ent[ds][ent].append(float(fval))
                else:
                    fail_by_ds_ent[ds].add(ent)
            else:
                fail_by_ds_ent[ds].add(ent)
                cons_by_ds_ent[ds][ent].append(-1.0)

    ranks_per_ent: dict[str, list[float]] = defaultdict(list)
    ds_valid_means: dict[str, dict[str, float]] = defaultdict(dict)
    ds_cons_means: dict[str, dict[str, float]] = defaultdict(dict)

    for ds in all_datasets:
        valid_entries: list[tuple[str, float]] = []
        failed_ents: list[str] = []
        for ent in entrants:
            c_vals = cons_by_ds_ent[ds].get(ent)
            if c_vals:
                ds_cons_means[ent][ds] = sum(c_vals) / len(c_vals)
            vals = valid_by_ds_ent[ds].get(ent)
            if vals:
                m = sum(vals) / len(vals)
                ds_valid_means[ent][ds] = m
                valid_entries.append((ent, m))
            elif ent in infra_only_by_ds_ent[ds] and ent not in fail_by_ds_ent[ds]:
                continue
            else:
                failed_ents.append(ent)

        ordered = sorted(valid_entries, key=lambda kv: kv[1], reverse=True)
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered) and abs(ordered[i][1] - ordered[j][1]) <= 1e-9:
                j += 1
            avg_rank = sum(range(i + 1, j + 1)) / (j - i)
            for k in range(i, j):
                ranks_per_ent[ordered[k][0]].append(avg_rank)
            i = j

        if failed_ents:
            start_r = len(ordered) + 1
            end_r = len(ordered) + len(failed_ents)
            fail_avg_rank = sum(range(start_r, end_r + 1)) / len(failed_ents)
            for ent in failed_ents:
                ranks_per_ent[ent].append(fail_avg_rank)

    n_expected_ds = len(all_datasets)
    standings: list[dict[str, Any]] = []
    for ent in entrants:
        v_map = ds_valid_means.get(ent, {})
        mean_sc = round(float(mean(v_map.values())), 6) if v_map else None
        v_cnt = valid_counts[ent]
        ef_cnt = entrant_fail_counts[ent]
        denom = v_cnt + ef_cnt
        comp_rate = (v_cnt / denom) if denom > 0 else 0.0

        if v_map:
            status_str = "OK"
        elif total_counts[ent] == 0:
            status_str = (
                "ELIMINATED_IN_PHASE_1"
                if (phase1_survivors_set is not None and ent not in phase1_survivors_set)
                else "NO_RECORDS"
            )
        elif entrant_fail_counts[ent] == 0:
            status_str = "INFRA_INVALID_ONLY"
        else:
            status_str = "NO_VALID_RUNS"

        r_list = ranks_per_ent.get(ent)
        m_rank = round(mean(r_list), 4) if r_list else float(len(entrants))
        med_rank = round(median(r_list), 4) if r_list else float(len(entrants))
        wt = wall_times[ent]

        standings.append(
            {
                "entrant_id": ent,
                "status": status_str,
                "phase1_survivor": (ent in phase1_survivors_set) if phase1_survivors_set is not None else True,
                "mean_rank": m_rank,
                "median_rank": med_rank,
                "mean_score": mean_sc,
                "completion_rate": round(comp_rate, 4),
                "valid_runs": v_cnt,
                "failures": ef_cnt,
                "infra_invalid_runs": infra_invalid_counts[ent],
                "total_runs": total_counts[ent],
                "valid_datasets": len(v_map),
                "expected_datasets": n_expected_ds,
                "dataset_coverage": round(len(v_map) / max(1, n_expected_ds), 4) if n_expected_ds > 0 else 0.0,
                "failure_breakdown": dict(sorted(failure_breakdown[ent].items())),
                "mean_train_time_s": round(mean(wt), 3) if wt else 0.0,
            }
        )

    standings.sort(
        key=lambda row: (
            row["valid_runs"] == 0,
            row["mean_rank"],
            -(row["mean_score"] if row["mean_score"] is not None else -999.0),
            -row["completion_rate"],
            row["entrant_id"],
        )
    )
    for pos, row in enumerate(standings, start=1):
        row["rank"] = pos

    return {
        "standings": standings,
        "n_datasets": n_expected_ds,
        "ds_means_per_ent": ds_valid_means,
        "ds_cons_means_per_ent": ds_cons_means,
    }


def _check_confirmation_integrity(
    records: Sequence[Mapping[str, Any]],
    *,
    eligible_entrants: Sequence[str],
    phase1_survivors: Sequence[str],
    phase1_datasets: Sequence[str] | set[str] | None,
    expected_seeds: Sequence[int] | None = None,
    expected_confirmation_datasets: Sequence[str] | set[str] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    elig_list = [str(e).strip() for e in eligible_entrants]
    if len(elig_list) < 2 or any(not e for e in elig_list):
        return False, f"Fewer than 2 valid eligible entrants ({len(elig_list)}).", {"error": "insufficient_eligible_entrants"}
    if len(set(elig_list)) != len(elig_list):
        return False, "Duplicate entrant IDs in eligible_entrants.", {"error": "duplicate_eligible_entrants"}

    elig_set = set(elig_list)
    surv_list = [str(e).strip() for e in phase1_survivors]
    if not surv_list:
        return False, "phase1_survivors must not be empty.", {"error": "empty_phase1_survivors"}
    unknown_surv = sorted(set(surv_list) - elig_set)
    if unknown_surv:
        return False, f"phase1_survivors contains ineligible entrants: {unknown_surv}", {"error": "ineligible_survivor"}

    # A run/seed is one immutable observation. Duplicates would silently change dataset
    # weights and invalidate every downstream confidence calculation.
    seen_run_keys: set[tuple[str, str, str, int]] = set()
    stage_b_seeds_by_ent_ds: dict[tuple[str, str], set[int]] = defaultdict(set)
    stage_b_datasets_by_ent: dict[str, set[str]] = defaultdict(set)
    survivor_set = set(surv_list)
    for r in records:
        ent = str(r.get("entrant_id", "")).strip()
        ds = str(r.get("dataset_id", "")).strip()
        if not ent or not ds:
            return False, "Record missing entrant_id or dataset_id; fail-closed.", {"error": "missing_record_identity"}
        if ent and ent not in elig_set:
            return False, f"Record contains ineligible entrant {ent!r}.", {"error": "ineligible_record_entrant"}
        if r.get("stage") != CampaignStage.CONFIRMATORY.value or str(r.get("fidelity") or "").strip().lower() != "high":
            continue
        raw_seed = r.get("seed")
        if raw_seed is None or isinstance(raw_seed, bool):
            return False, f"High-fidelity confirmation record for {ent!r}/{ds!r} has no valid seed.", {"error": "missing_confirmation_seed"}
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError, OverflowError):
            return False, f"High-fidelity confirmation record has invalid seed {raw_seed!r}.", {"error": "invalid_confirmation_seed"}
        run_key = (ent, ds, CampaignStage.CONFIRMATORY.value, seed)
        if run_key in seen_run_keys:
            return False, f"Duplicate confirmation observation for entrant={ent!r}, dataset={ds!r}, seed={seed}.", {"error": "duplicate_confirmation_run"}
        seen_run_keys.add(run_key)
        if ent in survivor_set:
            stage_b_seeds_by_ent_ds[(ent, ds)].add(seed)
            stage_b_datasets_by_ent[ent].add(ds)

    leak_fail_count = sum(1 for r in records if r.get("leakage_audit_passed") is False)
    invalidated_count = sum(1 for r in records if r.get("invalidated") is True)
    if leak_fail_count > 0 or invalidated_count > 0:
        return (
            False,
            f"Integrity failure: leakage_audit_failed={leak_fail_count}, invalidated={invalidated_count}.",
            {"leakage_failures": leak_fail_count, "invalidated_records": invalidated_count},
        )

    invalid_stage_recs = [r for r in records if r.get("stage") not in _VALID_STAGES]
    if invalid_stage_recs:
        return (
            False,
            f"Missing or unknown stage attribution on {len(invalid_stage_recs)} record(s); fail-closed.",
            {"invalid_stage_record_count": len(invalid_stage_recs)},
        )

    # Check Stage A / Stage B dataset disjointness (plus explicit phase1_datasets if supplied)
    stage_a_ds: set[str] = {str(d) for d in (phase1_datasets or ())}
    stage_b_ds: set[str] = set()
    stage_a_ext: set[str] = set()
    stage_b_ext: set[str] = set()
    stage_a_did: set[str] = set()
    stage_b_did: set[str] = set()
    stage_a_fam: set[str] = set()
    stage_b_fam: set[str] = set()

    for r in records:
        st = r.get("stage")
        ds_id = str(r.get("dataset_id", "")).strip()
        if not ds_id:
            return False, "Record missing dataset_id; fail-closed.", {"error": "missing_dataset_id"}

        pool_role = str(r.get("pool_role", "")).strip().lower()
        source_stage = str(r.get("source_stage", "")).strip()
        if st == CampaignStage.CONFIRMATORY.value and (
            "phase_1" in pool_role or source_stage == CampaignStage.SCREENING.value
        ):
            return (
                False,
                f"Dataset {ds_id!r} carries conflicting Phase 1 / Phase 2 stage metadata.",
                {"conflicting_dataset": ds_id},
            )

        if st == CampaignStage.SCREENING.value:
            stage_a_ds.add(ds_id)
            if r.get("external_id"):
                stage_a_ext.add(str(r["external_id"]).strip())
            if r.get("openml_data_id") is not None:
                stage_a_did.add(str(r["openml_data_id"]).strip())
            if r.get("dataset_family_key"):
                stage_a_fam.add(str(r["dataset_family_key"]).strip())
        elif st == CampaignStage.CONFIRMATORY.value:
            stage_b_ds.add(ds_id)
            if r.get("external_id"):
                stage_b_ext.add(str(r["external_id"]).strip())
            if r.get("openml_data_id") is not None:
                stage_b_did.add(str(r["openml_data_id"]).strip())
            if r.get("dataset_family_key"):
                stage_b_fam.add(str(r["dataset_family_key"]).strip())

    overlap_ds = sorted(stage_a_ds & stage_b_ds)
    overlap_ext = sorted(stage_a_ext & stage_b_ext)
    overlap_did = sorted(stage_a_did & stage_b_did)
    overlap_fam = sorted(stage_a_fam & stage_b_fam)
    if overlap_ds or overlap_ext or overlap_did or overlap_fam:
        return (
            False,
            f"Phase 1 / Phase 2 dataset overlap detected (dataset_id={overlap_ds}, "
            f"external_id={overlap_ext}, openml_data_id={overlap_did}, family={overlap_fam}).",
            {
                "overlap_dataset_ids": overlap_ds,
                "overlap_external_ids": overlap_ext,
                "overlap_openml_data_ids": overlap_did,
                "overlap_family_keys": overlap_fam,
            },
        )

    declared_expected_ds = {
        str(d) for d in (expected_confirmation_datasets or ()) if str(d)
    }
    declared_expected_seeds = {int(s) for s in (expected_seeds or ())}
    coverage_specified = bool(declared_expected_ds) and bool(declared_expected_seeds)
    expected_ds = set(declared_expected_ds)
    if not expected_ds:
        all_observed = [stage_b_datasets_by_ent.get(e, set()) for e in survivor_set]
        expected_ds = set().union(*all_observed) if all_observed else set()
    expected_seed_set = set(declared_expected_seeds)
    coverage_gaps: list[dict[str, Any]] = []
    for ent in sorted(survivor_set):
        for ds in sorted(expected_ds):
            observed_seeds = stage_b_seeds_by_ent_ds.get((ent, ds), set())
            wanted_seeds = expected_seed_set
            if not wanted_seeds:
                wanted_seeds = set().union(
                    *(stage_b_seeds_by_ent_ds.get((other, ds), set()) for other in survivor_set)
                )
            if not wanted_seeds or observed_seeds != wanted_seeds:
                coverage_gaps.append(
                    {
                        "entrant_id": ent,
                        "dataset_id": ds,
                        "expected_seeds": sorted(wanted_seeds),
                        "observed_seeds": sorted(observed_seeds),
                    }
                )

    return True, "integrity_verified", {
        "stage_a_datasets_observed": sorted(stage_a_ds),
        "stage_b_datasets_observed": sorted(stage_b_ds),
        "expected_confirmation_datasets": sorted(expected_ds),
        "confirmation_coverage_specified": coverage_specified,
        "confirmation_coverage_complete": coverage_specified and not coverage_gaps,
        "confirmation_coverage_gaps": coverage_gaps,
    }


def evaluate_one_day_confirmation(
    records: Sequence[Mapping[str, Any]],
    *,
    eligible_entrants: Sequence[str],
    phase1_survivors: Sequence[str],
    phase1_leader: str | None = None,
    phase1_datasets: Sequence[str] | set[str] | None = None,
    expected_seeds: Sequence[int] | None = None,
    expected_confirmation_datasets: Sequence[str] | set[str] | None = None,
    alpha_conf: float = ONE_DAY_ALPHA_CONF,
    rope_delta: float = ONE_DAY_ROPE_DELTA,
    min_completion_rate: float = ONE_DAY_MIN_COMPLETION_RATE,
    min_paired_coverage: float = ONE_DAY_MIN_PAIRED_COVERAGE,
    min_confirmation_datasets: int = ONE_DAY_MIN_CONFIRMATION_DATASETS,
    deadline_reached: bool = False,
) -> dict[str, Any]:
    """Evaluate reserved Phase-2 outcomes; current candidate cannot certify winners or ties.

    Strict rules enforced:
      - Fail-closed integrity checks -> FAILED_INTEGRITY.
      - Filters strictly to stage == 'stage_b_confirmatory' and fidelity == 'high' for primary PQ inference.
      - Unordered-pair two-sided betting CS at alpha_pair_2 = alpha_conf / max(1, C(|S_conf|, 2)).
      - Conservative 5-component overall_complete_automl composite gate (no silent renormalization):
        can only downgrade a PQ-separated champion to INCONCLUSIVE, never promote a non-PQ winner.
      - Never forces a winner when deadline_reached=True.

    Statistical certification is deliberately disabled for this candidate. There is no public
    boolean or caller-supplied flag that can attest away the unresolved sampling assumptions.
    """
    if not (0.0 < float(alpha_conf) < 1.0) or not math.isfinite(float(alpha_conf)):
        raise ValueError(f"alpha_conf must be in (0, 1), got {alpha_conf!r}")

    statistical_assumptions_validated = False
    ok_integrity, integrity_reason, integrity_meta = _check_confirmation_integrity(
        records,
        eligible_entrants=eligible_entrants,
        phase1_survivors=phase1_survivors,
        phase1_datasets=phase1_datasets,
        expected_seeds=expected_seeds,
        expected_confirmation_datasets=expected_confirmation_datasets,
    )
    all_entrants = list(dict.fromkeys([str(e).strip() for e in eligible_entrants if str(e).strip()]))
    if not ok_integrity:
        return {
            "verdict": OneDayVerdict.FAILED_INTEGRITY.value,
            "reason": integrity_reason,
            "integrity_passed": False,
            "deadline_reached": bool(deadline_reached),
            "leader": None,
            "runner_up": None,
            "phase1_leader": phase1_leader,
            "phase1_survivors": list(phase1_survivors),
            "alpha_conf": float(alpha_conf),
            "alpha_pair_2": None,
            "rope_delta": float(rope_delta),
            "n_attempted_confirm_datasets": 0,
            "leaderboards": {},
            "pairwise_vs_leader": {},
            "all_pairs": {},
            "audit": integrity_meta,
        }

    survivors = list(dict.fromkeys(str(e).strip() for e in phase1_survivors))
    survivors_set = set(survivors)

    # Strict Phase-2 confirmatory + high-fidelity filtering
    confirm_high_recs = [
        r
        for r in records
        if r.get("stage") == CampaignStage.CONFIRMATORY.value
        and str(r.get("fidelity") or "").strip().lower() == "high"
    ]
    non_high_stage_b_count = sum(
        1
        for r in records
        if r.get("stage") == CampaignStage.CONFIRMATORY.value
        and str(r.get("fidelity") or "").strip().lower() != "high"
    )
    gen_recs = [r for r in confirm_high_recs if _is_non_iid_record(r)]
    rob_recs = [r for r in records if r.get("stage") == CampaignStage.ROBUSTNESS.value]
    rel_recs = confirm_high_recs + rob_recs

    pq_board = _rank_board_lightweight(
        confirm_high_recs,
        all_entrants=all_entrants,
        score_extractor=_extract_skill,
        phase1_survivors_set=survivors_set,
    )
    gen_board = (
        _rank_board_lightweight(
            gen_recs,
            all_entrants=all_entrants,
            score_extractor=_extract_skill,
            phase1_survivors_set=survivors_set,
        )
        if gen_recs
        else {"standings": [], "n_datasets": 0, "ds_means_per_ent": {}}
    )
    ce_board = _rank_board_lightweight(
        confirm_high_recs,
        all_entrants=all_entrants,
        score_extractor=_compute_eff_score,
        phase1_survivors_set=survivors_set,
    )
    rob_board = (
        _rank_board_lightweight(
            rob_recs,
            all_entrants=all_entrants,
            score_extractor=_extract_skill,
            phase1_survivors_set=survivors_set,
        )
        if rob_recs
        else {"standings": [], "n_datasets": 0, "ds_means_per_ent": {}}
    )

    def _rel_extractor(r: Mapping[str, Any]) -> float | None:
        outcome, _ = _classify_outcome(r)
        if outcome == RecordOutcomeKind.VALID:
            return 1.0
        if outcome == RecordOutcomeKind.ENTRANT_FAILURE:
            return 0.0
        return None

    rel_board = _rank_board_lightweight(
        rel_recs,
        all_entrants=all_entrants,
        score_extractor=_rel_extractor,
        phase1_survivors_set=survivors_set,
        score_failures_with_extractor=True,
    )

    # Zero-renormalization 5-component overall_complete_automl composite across ALL eligible entrants
    def _lookup_valid(board: Mapping[str, Any], *, use_completion: bool = False) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for row in board.get("standings", []):
            eid = row["entrant_id"]
            if use_completion:
                out[eid] = float(row["completion_rate"]) if row.get("total_runs", 0) > 0 else None
            else:
                out[eid] = float(row["mean_score"]) if row.get("mean_score") is not None else None
        return out

    pq_map = _lookup_valid(pq_board)
    gen_map = _lookup_valid(gen_board)
    rel_map = _lookup_valid(rel_board, use_completion=True)
    rob_map = _lookup_valid(rob_board)
    ce_map = _lookup_valid(ce_board)

    weighted_components = [
        ("predictive_quality", float(ONE_DAY_COMPOSITE_WEIGHTS["predictive_quality"]), pq_map),
        ("generalization", float(ONE_DAY_COMPOSITE_WEIGHTS["generalization"]), gen_map),
        ("reliability", float(ONE_DAY_COMPOSITE_WEIGHTS["reliability"]), rel_map),
        ("robustness", float(ONE_DAY_COMPOSITE_WEIGHTS["robustness"]), rob_map),
        ("compute_efficiency", float(ONE_DAY_COMPOSITE_WEIGHTS["compute_efficiency"]), ce_map),
    ]

    pq_by_ent = {row["entrant_id"]: row for row in pq_board["standings"]}
    overall_rows: list[dict[str, Any]] = []
    for ent in all_entrants:
        comp_values = {name: mp.get(ent) for name, _, mp in weighted_components}
        missing_components = [name for name, val in comp_values.items() if val is None]
        avail_w = sum(w for name, w, _ in weighted_components if comp_values[name] is not None)
        weighted_sum = sum(
            w * float(comp_values[name]) for name, w, _ in weighted_components if comp_values[name] is not None
        )
        is_complete = len(missing_components) == 0

        base_row = dict(pq_by_ent[ent])
        base_row["composite_complete"] = is_complete
        base_row["composite_status"] = "COMPLETE" if is_complete else "INCOMPLETE_COMPONENTS"
        base_row["composite_score"] = round(weighted_sum, 6) if is_complete else None
        base_row["provisional_weighted_contribution"] = round(weighted_sum, 6)
        base_row["available_weight_coverage"] = round(avail_w, 4)
        base_row["missing_components"] = missing_components
        base_row["components"] = comp_values
        overall_rows.append(base_row)

    overall_rows.sort(
        key=lambda r: (
            not bool(r["composite_complete"]),
            -(r["composite_score"] if r["composite_score"] is not None else r["provisional_weighted_contribution"]),
            r["mean_rank"],
            -float(r.get("completion_rate", 0.0)),
            r["entrant_id"],
        )
    )
    for pos, row in enumerate(overall_rows, start=1):
        row["rank"] = pos

    leaderboards = {
        "predictive_quality": pq_board["standings"],
        "generalization": gen_board["standings"],
        "reliability": rel_board["standings"],
        "robustness": rob_board["standings"],
        "compute_efficiency": ce_board["standings"],
        "overall_complete_automl": overall_rows,
    }

    # Count distinct confirmation datasets attempted by survivors (excluding pure all-infra datasets)
    attempted_confirm_datasets: set[str] = set()
    for r in confirm_high_recs:
        if str(r.get("entrant_id")) in survivors_set:
            outcome, _ = _classify_outcome(r)
            if outcome != RecordOutcomeKind.INFRA_INVALID:
                attempted_confirm_datasets.add(str(r["dataset_id"]))
    n_attempted_confirm_datasets = len(attempted_confirm_datasets)

    n_pairs_conf = max(1, len(survivors) * (len(survivors) - 1) // 2)
    alpha_pair_2 = float(alpha_conf) / float(n_pairs_conf)

    if len(survivors) < 2:
        leader_only = survivors[0] if survivors else None
        return {
            "verdict": OneDayVerdict.INCONCLUSIVE.value,
            "reason": "Fewer than 2 Phase-1 survivors supplied; cannot perform confirmatory comparison.",
            "integrity_passed": True,
            "deadline_reached": bool(deadline_reached),
            "leader": leader_only,
            "runner_up": None,
            "phase1_leader": phase1_leader,
            "phase1_leader_confirmed": (leader_only == phase1_leader) if phase1_leader else None,
            "phase1_survivors": survivors,
            "alpha_conf": float(alpha_conf),
            "alpha_pair_2": alpha_pair_2,
            "rope_delta": float(rope_delta),
            "n_attempted_confirm_datasets": n_attempted_confirm_datasets,
            "composite_gate_passed": False,
            "composite_gate_downgraded": False,
            "leaderboards": leaderboards,
            "pairwise_vs_leader": {},
            "all_pairs": {},
            "audit": {
                **integrity_meta,
                "non_high_stage_b_ignored": non_high_stage_b_count,
                "attempted_confirm_datasets": sorted(attempted_confirm_datasets),
            },
        }

    # Rank survivors on Phase-2 PQ
    survivor_pq_rows = [row for row in pq_board["standings"] if row["entrant_id"] in survivors_set]
    leader_id = survivor_pq_rows[0]["entrant_id"]
    runner_up_id = survivor_pq_rows[1]["entrant_id"]
    ds_valid = pq_board["ds_means_per_ent"]
    ds_cons = pq_board["ds_cons_means_per_ent"]

    # Unordered-pair betting CS + exact paired sign-flip cross-check across all pairs in S_conf
    all_pairs: dict[str, dict[str, Any]] = {}
    pair_lookup: dict[tuple[str, str], dict[str, Any]] = {}

    for idx_a, a in enumerate(survivors):
        for b in survivors[idx_a + 1 :]:
            ent_i, ent_j = (a, b) if a < b else (b, a)
            shared_valid = sorted(set(ds_valid.get(ent_i, {})) & set(ds_valid.get(ent_j, {})))
            shared_cons = sorted(set(ds_cons.get(ent_i, {})) & set(ds_cons.get(ent_j, {})))

            diffs_valid = [ds_valid[ent_i][ds] - ds_valid[ent_j][ds] for ds in shared_valid]
            diffs_cons = [ds_cons[ent_i][ds] - ds_cons[ent_j][ds] for ds in shared_cons]

            cs_v = betting_confidence_sequence(diffs_valid, lower_bound=-2.0, upper_bound=2.0, alpha=alpha_pair_2)
            cs_c = betting_confidence_sequence(diffs_cons, lower_bound=-2.0, upper_bound=2.0, alpha=alpha_pair_2)
            paired_cov = len(shared_valid) / float(max(1, n_attempted_confirm_datasets))

            if len(diffs_valid) >= 2:
                sf = paired_sign_flip(diffs_valid, alternative="two-sided", seed=42)
                sf_p = float(sf["p_value"])
                sf_method = str(sf["method"])
            else:
                sf_p = 1.0
                sf_method = "insufficient_units"

            pair_entry = {
                "entrant_a": ent_i,
                "entrant_b": ent_j,
                "n_shared_valid": len(shared_valid),
                "n_attempted_confirm_datasets": n_attempted_confirm_datasets,
                "paired_coverage": round(paired_cov, 4),
                "mean_diff": round(cs_v["mean_diff"], 6),
                "cs_low": round(cs_v["cs_low"], 6),
                "cs_high": round(cs_v["cs_high"], 6),
                "e_value_zero": cs_v["e_value_zero"],
                "cons_mean_diff": round(cs_c["mean_diff"], 6),
                "cons_cs_low": round(cs_c["cs_low"], 6),
                "cons_cs_high": round(cs_c["cs_high"], 6),
                "sign_flip_p_value": round(sf_p, 6),
                "sign_flip_method": sf_method,
                "alpha_pair_2": alpha_pair_2,
            }
            all_pairs[f"{ent_i}__vs__{ent_j}"] = pair_entry
            pair_lookup[(ent_i, ent_j)] = pair_entry

    def _oriented_pair(a: str, b: str) -> dict[str, Any]:
        if a < b:
            raw = pair_lookup[(a, b)]
            return {
                **raw,
                "entrant_a": a,
                "entrant_b": b,
            }
        raw = pair_lookup[(b, a)]
        return {
            "entrant_a": a,
            "entrant_b": b,
            "n_shared_valid": raw["n_shared_valid"],
            "n_attempted_confirm_datasets": raw["n_attempted_confirm_datasets"],
            "paired_coverage": raw["paired_coverage"],
            "mean_diff": round(-raw["mean_diff"], 6),
            "cs_low": round(-raw["cs_high"], 6),
            "cs_high": round(-raw["cs_low"], 6),
            "e_value_zero": raw["e_value_zero"],
            "cons_mean_diff": round(-raw["cons_mean_diff"], 6),
            "cons_cs_low": round(-raw["cons_cs_high"], 6),
            "cons_cs_high": round(-raw["cons_cs_low"], 6),
            "sign_flip_p_value": raw["sign_flip_p_value"],
            "sign_flip_method": raw["sign_flip_method"],
            "alpha_pair_2": raw["alpha_pair_2"],
        }

    pairwise_vs_leader: dict[str, dict[str, Any]] = {}
    for row in survivor_pq_rows[1:]:
        opp_id = row["entrant_id"]
        oriented = _oriented_pair(leader_id, opp_id)
        comp_delta = float(pq_by_ent[leader_id]["completion_rate"]) - float(pq_by_ent[opp_id]["completion_rate"])
        oriented["completion_delta"] = round(comp_delta, 4)
        pairwise_vs_leader[opp_id] = oriented

    leader_comp_rate = float(pq_by_ent[leader_id]["completion_rate"])
    confirmation_coverage_complete = bool(integrity_meta.get("confirmation_coverage_complete", False))
    pq_beats_all = (
        n_attempted_confirm_datasets >= int(min_confirmation_datasets)
        and confirmation_coverage_complete
        and leader_comp_rate >= float(min_completion_rate)
        and bool(pairwise_vs_leader)
        and all(
            float(pw["paired_coverage"]) >= float(min_paired_coverage)
            and float(pw["paired_coverage"]) >= 1.0 - 1e-9
            and float(pw["completion_delta"]) >= ONE_DAY_MAX_COMPLETION_DEFICIT
            and float(pw["cs_low"]) > 0.0
            and float(pw["mean_diff"]) >= float(rope_delta)
            and float(pw["cons_cs_low"]) > 0.0
            and float(pw["cons_mean_diff"]) >= float(rope_delta)
            for pw in pairwise_vs_leader.values()
        )
    )

    # Conservative 5-component overall_complete_automl composite gate (downgrade only, never promote non-PQ)
    overall_by_ent = {row["entrant_id"]: row for row in overall_rows}
    leader_overall = overall_by_ent[leader_id]
    top_overall = overall_rows[0]
    composite_complete_for_leader = bool(leader_overall["composite_complete"])
    composite_leader_is_pq_leader = top_overall["entrant_id"] == leader_id
    composite_gate_passed = composite_complete_for_leader and composite_leader_is_pq_leader
    composite_gate_downgraded = False

    if pq_beats_all and composite_gate_passed and statistical_assumptions_validated:
        verdict = OneDayVerdict.CERTIFIED_WINNER.value
        top_pw = pairwise_vs_leader[runner_up_id]
        reason = (
            f"{leader_id} certified winner over {len(survivors) - 1} survivor(s) across "
            f"{n_attempted_confirm_datasets} confirmation datasets (vs {runner_up_id}: "
            f"mean_diff={top_pw['mean_diff']:+.4f}, CS=[{top_pw['cs_low']:+.4f}, {top_pw['cs_high']:+.4f}], "
            f"paired_cov={top_pw['paired_coverage']:.2f}, sign_flip_p={top_pw['sign_flip_p_value']:.4g}, "
            f"composite={leader_overall['composite_score']:.4f} #1)."
        )
    elif pq_beats_all and composite_gate_passed and not statistical_assumptions_validated:
        verdict = OneDayVerdict.INCONCLUSIVE.value
        reason = (
            "Predictive-quality comparisons meet the numerical thresholds, but no reviewed sampling model "
            "justifies the stated family-wise selection-error guarantee for this dataset/seed design."
        )
    elif pq_beats_all and not composite_gate_passed:
        verdict = OneDayVerdict.INCONCLUSIVE.value
        composite_gate_downgraded = True
        if not composite_complete_for_leader:
            reason = (
                f"{leader_id} achieved PQ separation across {n_attempted_confirm_datasets} confirmation datasets, "
                f"but 5-component overall_complete_automl composite is incomplete "
                f"(missing={leader_overall['missing_components']}); downgraded to INCONCLUSIVE without renormalization."
            )
        else:
            reason = (
                f"{leader_id} achieved PQ separation, but conservative 5-component composite is led by "
                f"{top_overall['entrant_id']} ({top_overall['composite_score']}); downgraded to INCONCLUSIVE "
                "(never promoting non-PQ winner)."
            )
    else:
        # Check VERIFIED_TIE among top contenders not separated by PQ
        top_contenders = [leader_id] + [
            opp_id
            for opp_id, pw in pairwise_vs_leader.items()
            if not (float(pw["cs_low"]) > 0.0 and float(pw["mean_diff"]) >= float(rope_delta))
        ]
        tie_pairs_ok = False
        if (
            statistical_assumptions_validated
            and confirmation_coverage_complete
            and n_attempted_confirm_datasets >= int(min_confirmation_datasets)
            and len(top_contenders) >= 2
        ):
            contender_comp_ok = all(
                float(pq_by_ent[c]["completion_rate"]) >= float(min_completion_rate) for c in top_contenders
            )
            all_contender_pairs_within_rope = True
            for idx_u, u in enumerate(top_contenders):
                for v in top_contenders[idx_u + 1 :]:
                    pw_uv = _oriented_pair(u, v)
                    if (
                        float(pw_uv["paired_coverage"]) < float(min_paired_coverage)
                        or max(abs(float(pw_uv["cs_low"])), abs(float(pw_uv["cs_high"]))) > float(rope_delta)
                    ):
                        all_contender_pairs_within_rope = False
                        break
                if not all_contender_pairs_within_rope:
                    break
            tie_pairs_ok = contender_comp_ok and all_contender_pairs_within_rope

        if tie_pairs_ok:
            verdict = OneDayVerdict.VERIFIED_TIE.value
            reason = (
                f"Top contenders {top_contenders} have all pairwise betting CSs strictly within ROPE "
                f"+/-{rope_delta} across {n_attempted_confirm_datasets} confirmation datasets "
                f"(paired_coverage >= {min_paired_coverage})."
            )
        else:
            verdict = OneDayVerdict.INCONCLUSIVE.value
            top_pw = pairwise_vs_leader[runner_up_id]
            deadline_note = " (halted at 24h deadline without forcing a winner)" if deadline_reached else ""
            reason = (
                f"Confirmatory certification criteria not met{deadline_note}: "
                f"n_confirm={n_attempted_confirm_datasets}/{min_confirmation_datasets}, "
                f"{leader_id} vs {runner_up_id} mean_diff={top_pw['mean_diff']:+.4f}, "
                f"CS=[{top_pw['cs_low']:+.4f}, {top_pw['cs_high']:+.4f}], "
                f"paired_cov={top_pw['paired_coverage']:.2f}."
            )

    return {
        "verdict": verdict,
        "reason": reason,
        "integrity_passed": True,
        "deadline_reached": bool(deadline_reached),
        "leader": leader_id,
        "runner_up": runner_up_id,
        "phase1_leader": phase1_leader,
        "phase1_leader_confirmed": (leader_id == phase1_leader) if phase1_leader is not None else None,
        "phase1_survivors": survivors,
        "alpha_conf": float(alpha_conf),
        "alpha_pair_2": alpha_pair_2,
        "rope_delta": float(rope_delta),
        "n_attempted_confirm_datasets": n_attempted_confirm_datasets,
        "pq_separation_passed": pq_beats_all,
        "statistical_assumptions_validated": bool(statistical_assumptions_validated),
        "confirmation_coverage_complete": confirmation_coverage_complete,
        "composite_gate_passed": composite_gate_passed,
        "composite_gate_downgraded": composite_gate_downgraded,
        "leaderboards": leaderboards,
        "pairwise_vs_leader": pairwise_vs_leader,
        "all_pairs": all_pairs,
        "audit": {
            **integrity_meta,
            "non_high_stage_b_ignored": non_high_stage_b_count,
            "attempted_confirm_datasets": sorted(attempted_confirm_datasets),
            "n_confirm_high_records": len(confirm_high_recs),
            "n_stage_c_records": len(rob_recs),
        },
    }


__all__ = ["evaluate_one_day_confirmation"]
