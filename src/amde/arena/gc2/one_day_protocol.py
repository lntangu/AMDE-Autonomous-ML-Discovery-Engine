"""AMDE GC2 One-Day Championship (Protocol 2.1.0-one-day) constants, enums, and validators."""

from __future__ import annotations

import json
import math
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .budget import BudgetValidationError
from .protocol import (
    ALLOWED_CONTINGENCY_FAILURE_CLASSES,
    FROZEN_TIER_RESOURCE_POLICY,
    RunLifecycleState,
)


GC2_ONE_DAY_PROTOCOL_VERSION = "2.1.0-one-day"
GC2_ONE_DAY_MISSION_ID = "AMDE-GC2-ONE-DAY-001"
ONE_DAY_MAX_WALL_CLOCK_S = 86400.0
ONE_DAY_FWER_ALPHA = 0.01
ONE_DAY_ALPHA_ELIM = 0.005
ONE_DAY_ALPHA_CONF = 0.005
ONE_DAY_ALPHA_ELIM_SKILL = 0.004
ONE_DAY_ALPHA_ELIM_RELIABILITY = 0.001
ONE_DAY_ROPE_DELTA = 0.01
ONE_DAY_MIN_COMPLETION_RATE = 0.75
ONE_DAY_MIN_PAIRED_COVERAGE = 0.75
ONE_DAY_MAX_COMPLETION_DEFICIT = -0.10
ONE_DAY_MIN_CONFIRMATION_DATASETS = 12
ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM = 8
ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS = 1
ONE_DAY_MIN_LOW_HARD_WALL_GRACE_S = 75.0
ONE_DAY_STAGE_C_CONDITIONS_COUNT = 8

ONE_DAY_COMPOSITE_WEIGHTS: dict[str, float] = {
    "predictive_quality": 0.45,
    "generalization": 0.20,
    "reliability": 0.15,
    "robustness": 0.10,
    "compute_efficiency": 0.10,
}


class OneDayValidationError(BudgetValidationError):
    """Raised when a GC2 One-Day protocol or campaign specification violates protocol invariants."""


class OneDayVerdict(str, Enum):
    CERTIFIED_WINNER = "CERTIFIED_WINNER"
    VERIFIED_TIE = "VERIFIED_TIE"
    INCONCLUSIVE = "INCONCLUSIVE"
    FAILED_INTEGRITY = "FAILED_INTEGRITY"


class FidelityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


ONE_DAY_FIDELITY_BUDGETS_S: dict[str, dict[str, float]] = {
    FidelityLevel.LOW.value: {"small": 20.0, "medium": 30.0, "large": 45.0},
    FidelityLevel.MEDIUM.value: {"small": 40.0, "medium": 80.0, "large": 135.0},
    FidelityLevel.HIGH.value: {"small": 60.0, "medium": 180.0, "large": 300.0},
}


def _build_fidelity_resource_policy() -> Mapping[str, Mapping[str, Mapping[str, Any]]]:
    out: dict[str, Mapping[str, Mapping[str, Any]]] = {}
    for fid in (FidelityLevel.LOW.value, FidelityLevel.MEDIUM.value, FidelityLevel.HIGH.value):
        tier_map: dict[str, Mapping[str, Any]] = {}
        for tier in ("small", "medium", "large"):
            base = dict(FROZEN_TIER_RESOURCE_POLICY[tier])
            base["time_budget_s"] = float(ONE_DAY_FIDELITY_BUDGETS_S[fid][tier])
            if fid in (FidelityLevel.LOW.value, FidelityLevel.MEDIUM.value):
                base["hard_wall_grace_s"] = max(float(base["hard_wall_grace_s"]), ONE_DAY_MIN_LOW_HARD_WALL_GRACE_S)
            tier_map[tier] = MappingProxyType(base)
        out[fid] = MappingProxyType(tier_map)
    return MappingProxyType(out)


ONE_DAY_RESOURCE_POLICY_BY_FIDELITY: Mapping[str, Mapping[str, Mapping[str, Any]]] = _build_fidelity_resource_policy()


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _is_strict_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int)


def get_one_day_fidelity_budget_s(fidelity: FidelityLevel | str, tier: str) -> float:
    """Return the pre-registered time budget in seconds for a fidelity level and dataset tier."""
    fid_key = FidelityLevel(str(fidelity).strip().lower()).value
    tier_key = str(tier or "").strip().lower()
    if tier_key not in ONE_DAY_FIDELITY_BUDGETS_S[fid_key]:
        raise ValueError(f"Unknown One-Day tier {tier!r} for fidelity {fid_key!r}.")
    return float(ONE_DAY_FIDELITY_BUDGETS_S[fid_key][tier_key])


def get_one_day_tier_resource_policy(fidelity: FidelityLevel | str, tier: str) -> dict[str, Any]:
    """Return a mutable copy of the frozen resource parity policy for a One-Day fidelity and tier."""
    fid_key = FidelityLevel(str(fidelity).strip().lower()).value
    tier_key = str(tier or "").strip().lower()
    if tier_key not in ONE_DAY_RESOURCE_POLICY_BY_FIDELITY[fid_key]:
        raise ValueError(f"Unknown One-Day tier {tier!r} for fidelity {fid_key!r}.")
    return dict(ONE_DAY_RESOURCE_POLICY_BY_FIDELITY[fid_key][tier_key])


def load_one_day_spec_file(path: Path | str) -> dict[str, Any]:
    """Load a JSON or YAML One-Day protocol/campaign file without top-level optional yaml import."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
    else:
        import yaml  # lazy optional dependency import

        obj = yaml.safe_load(text)
    if not isinstance(obj, Mapping):
        raise ValueError(f"Expected mapping in {p}, got {type(obj).__name__}")
    return dict(obj)


def _validate_composite_weights(weights: Any, errors: list[str]) -> None:
    if not isinstance(weights, Mapping) or not weights:
        errors.append("composite_weights must be a non-empty mapping")
        return

    expected_keys = set(ONE_DAY_COMPOSITE_WEIGHTS.keys())
    actual_keys = {str(k) for k in weights.keys()}
    if actual_keys != expected_keys:
        errors.append(
            f"composite_weights keys mismatch: missing={sorted(expected_keys - actual_keys)} extra={sorted(actual_keys - expected_keys)}"
        )

    total_w = 0.0
    for k, v in weights.items():
        if not _is_finite_number(v) or float(v) < 0.0:
            errors.append(f"Invalid composite weight for {k!r}: {v!r}")
        else:
            fv = float(v)
            total_w += fv
            if str(k) in ONE_DAY_COMPOSITE_WEIGHTS and abs(fv - ONE_DAY_COMPOSITE_WEIGHTS[str(k)]) > 1e-9:
                errors.append(
                    f"composite_weights[{k!r}] must remain fixed at {ONE_DAY_COMPOSITE_WEIGHTS[str(k)]}, got {fv}"
                )
    if abs(total_w - 1.0) > 1e-6:
        errors.append(f"composite_weights must sum to 1.0, got {total_w}")


def _validate_fidelity_budgets(fb: Any, errors: list[str]) -> None:
    if not isinstance(fb, Mapping):
        errors.append("fidelity_budgets_s must be a mapping")
        return
    for fid_level in (FidelityLevel.LOW.value, FidelityLevel.MEDIUM.value, FidelityLevel.HIGH.value):
        tier_map = fb.get(fid_level)
        if not isinstance(tier_map, Mapping):
            errors.append(f"fidelity_budgets_s.{fid_level} must be a mapping")
            continue
        for tier_name, expected_s in ONE_DAY_FIDELITY_BUDGETS_S[fid_level].items():
            val = tier_map.get(tier_name)
            if not _is_finite_number(val) or float(val) <= 0.0:
                errors.append(f"fidelity_budgets_s.{fid_level}.{tier_name} must be > 0, got {val!r}")
            elif abs(float(val) - expected_s) > 1e-9:
                errors.append(
                    f"fidelity_budgets_s.{fid_level}.{tier_name} must be {expected_s}, got {val!r}"
                )


def _validate_resource_policy_by_fidelity(res_pol: Any, errors: list[str]) -> None:
    if not isinstance(res_pol, Mapping):
        errors.append("resource_policy_by_fidelity must be a mapping")
        return
    for fid_level in (FidelityLevel.LOW.value, FidelityLevel.MEDIUM.value, FidelityLevel.HIGH.value):
        tier_map = res_pol.get(fid_level)
        if not isinstance(tier_map, Mapping):
            errors.append(f"resource_policy_by_fidelity.{fid_level} must be a mapping")
            continue
        for tier_name in ("small", "medium", "large"):
            pol = tier_map.get(tier_name)
            if not isinstance(pol, Mapping):
                errors.append(f"resource_policy_by_fidelity.{fid_level}.{tier_name} must be a mapping")
                continue
            grace = pol.get("hard_wall_grace_s")
            if not _is_finite_number(grace) or float(grace) <= 0.0:
                errors.append(
                    f"resource_policy_by_fidelity.{fid_level}.{tier_name}.hard_wall_grace_s must be > 0, got {grace!r}"
                )
            elif fid_level == FidelityLevel.LOW.value and float(grace) < ONE_DAY_MIN_LOW_HARD_WALL_GRACE_S:
                errors.append(
                    f"resource_policy_by_fidelity.low.{tier_name}.hard_wall_grace_s must be >= "
                    f"{ONE_DAY_MIN_LOW_HARD_WALL_GRACE_S} for slow-startup guard, got {grace!r}"
                )
            tb = pol.get("time_budget_s")
            expected_tb = ONE_DAY_FIDELITY_BUDGETS_S[fid_level][tier_name]
            if not _is_finite_number(tb) or abs(float(tb) - expected_tb) > 1e-9:
                errors.append(
                    f"resource_policy_by_fidelity.{fid_level}.{tier_name}.time_budget_s must be {expected_tb}, got {tb!r}"
                )
            if pol.get("memory") != pol.get("memory_swap"):
                errors.append(
                    f"resource_policy_by_fidelity.{fid_level}.{tier_name} must enforce memory_swap == memory"
                )
            if fid_level == FidelityLevel.HIGH.value:
                ref = FROZEN_TIER_RESOURCE_POLICY[tier_name]
                for key in ("cpus", "threads", "memory", "memory_swap", "pids_limit"):
                    if pol.get(key) != ref[key]:
                        errors.append(
                            f"resource_policy_by_fidelity.high.{tier_name}.{key} must match GC2 2.0.0 parity "
                            f"({ref[key]!r}), got {pol.get(key)!r}"
                        )


def validate_one_day_protocol_spec(raw: Mapping[str, Any]) -> list[str]:
    """Validate a GC2 One-Day protocol definition mapping and return a list of errors (empty if valid)."""
    if not isinstance(raw, Mapping):
        return ["protocol specification must be a mapping"]

    errors: list[str] = []
    if str(raw.get("protocol_version")) != GC2_ONE_DAY_PROTOCOL_VERSION:
        errors.append(
            f"protocol_version must be {GC2_ONE_DAY_PROTOCOL_VERSION!r}, got {raw.get('protocol_version')!r}"
        )

    if "mission_id" in raw and str(raw.get("mission_id")) != GC2_ONE_DAY_MISSION_ID:
        errors.append(f"mission_id must be {GC2_ONE_DAY_MISSION_ID!r}, got {raw.get('mission_id')!r}")

    verdicts = set(raw.get("verdicts") or [])
    expected_verdicts = {v.value for v in OneDayVerdict}
    if verdicts != expected_verdicts:
        errors.append(
            f"verdicts mismatch: missing={sorted(expected_verdicts - verdicts)} extra={sorted(verdicts - expected_verdicts)}"
        )

    states = set(raw.get("run_lifecycle_states") or [])
    expected_states = {s.value for s in RunLifecycleState}
    if states != expected_states:
        errors.append(
            f"run_lifecycle_states mismatch: missing={sorted(expected_states - states)} extra={sorted(states - expected_states)}"
        )

    _validate_composite_weights(raw.get("composite_weights"), errors)

    thresholds = raw.get("statistical_thresholds")
    if not isinstance(thresholds, Mapping):
        errors.append("statistical_thresholds must be a mapping")
        thresholds = {}

    fwer_alpha = thresholds.get("fwer_alpha", thresholds.get("alpha"))
    if not _is_finite_number(fwer_alpha) or not (0.0 < float(fwer_alpha) <= ONE_DAY_FWER_ALPHA + 1e-12):
        errors.append(
            f"statistical_thresholds.fwer_alpha must be in (0, {ONE_DAY_FWER_ALPHA}], got {fwer_alpha!r}"
        )

    alpha_elim = thresholds.get("alpha_elim")
    alpha_conf = thresholds.get("alpha_conf")
    if not _is_finite_number(alpha_elim) or float(alpha_elim) <= 0.0:
        errors.append(f"statistical_thresholds.alpha_elim must be > 0, got {alpha_elim!r}")
    if not _is_finite_number(alpha_conf) or float(alpha_conf) <= 0.0:
        errors.append(f"statistical_thresholds.alpha_conf must be > 0, got {alpha_conf!r}")
    if _is_finite_number(alpha_elim) and _is_finite_number(alpha_conf):
        total_split = float(alpha_elim) + float(alpha_conf)
        if total_split > ONE_DAY_FWER_ALPHA + 1e-12:
            errors.append(f"alpha_elim + alpha_conf must be <= {ONE_DAY_FWER_ALPHA}, got {total_split}")
        if _is_finite_number(fwer_alpha) and total_split > float(fwer_alpha) + 1e-12:
            errors.append(f"alpha_elim + alpha_conf ({total_split}) exceeds fwer_alpha ({fwer_alpha})")

    if "alpha_elim_skill" in thresholds or "alpha_elim_reliability" in thresholds:
        a_sk = thresholds.get("alpha_elim_skill")
        a_rel = thresholds.get("alpha_elim_reliability")
        if not _is_finite_number(a_sk) or float(a_sk) <= 0.0:
            errors.append(f"statistical_thresholds.alpha_elim_skill must be > 0, got {a_sk!r}")
        if not _is_finite_number(a_rel) or float(a_rel) <= 0.0:
            errors.append(f"statistical_thresholds.alpha_elim_reliability must be > 0, got {a_rel!r}")
        if _is_finite_number(a_sk) and _is_finite_number(a_rel) and _is_finite_number(alpha_elim):
            if float(a_sk) + float(a_rel) > float(alpha_elim) + 1e-12:
                errors.append("alpha_elim_skill + alpha_elim_reliability exceeds alpha_elim")

    rope = thresholds.get("rope_norm_score_delta", thresholds.get("rope_delta"))
    if not _is_finite_number(rope) or abs(float(rope) - ONE_DAY_ROPE_DELTA) > 1e-9:
        errors.append(f"statistical_thresholds.rope_norm_score_delta must be {ONE_DAY_ROPE_DELTA}, got {rope!r}")

    min_comp = thresholds.get("min_completion_rate")
    if not _is_finite_number(min_comp) or not (ONE_DAY_MIN_COMPLETION_RATE <= float(min_comp) <= 1.0):
        errors.append(
            f"statistical_thresholds.min_completion_rate must be in [{ONE_DAY_MIN_COMPLETION_RATE}, 1.0], got {min_comp!r}"
        )

    min_cov = thresholds.get("min_paired_coverage")
    if not _is_finite_number(min_cov) or not (ONE_DAY_MIN_PAIRED_COVERAGE <= float(min_cov) <= 1.0):
        errors.append(
            f"statistical_thresholds.min_paired_coverage must be in [{ONE_DAY_MIN_PAIRED_COVERAGE}, 1.0], got {min_cov!r}"
        )

    min_conf_ds = thresholds.get("min_confirmation_datasets")
    if not _is_strict_int(min_conf_ds) or int(min_conf_ds) < ONE_DAY_MIN_CONFIRMATION_DATASETS:
        errors.append(
            f"statistical_thresholds.min_confirmation_datasets must be >= {ONE_DAY_MIN_CONFIRMATION_DATASETS}, got {min_conf_ds!r}"
        )

    if "min_exploration_datasets_before_elim" in thresholds:
        min_exp_ds = thresholds.get("min_exploration_datasets_before_elim")
        if not _is_strict_int(min_exp_ds) or int(min_exp_ds) < ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM:
            errors.append(
                f"statistical_thresholds.min_exploration_datasets_before_elim must be >= "
                f"{ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM}, got {min_exp_ds!r}"
            )

    if thresholds.get("composite_requires_all_components") is not True:
        errors.append("statistical_thresholds.composite_requires_all_components must be true")

    _validate_fidelity_budgets(raw.get("fidelity_budgets_s"), errors)

    if "resource_policy_by_fidelity" in raw:
        _validate_resource_policy_by_fidelity(raw.get("resource_policy_by_fidelity"), errors)

    exec_pol = raw.get("execution_policy")
    if not isinstance(exec_pol, Mapping):
        errors.append("execution_policy must be a mapping")
        exec_pol = {}

    max_conc = exec_pol.get("max_concurrent_main_entrants")
    if not _is_strict_int(max_conc) or int(max_conc) != ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS:
        errors.append(
            f"execution_policy.max_concurrent_main_entrants must be {ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS}, got {max_conc!r}"
        )

    if exec_pol.get("gpu_separate_track") is not True:
        errors.append("execution_policy.gpu_separate_track must be true")

    wall_s = exec_pol.get("max_wall_clock_s")
    if not _is_finite_number(wall_s) or not (0.0 < float(wall_s) <= ONE_DAY_MAX_WALL_CLOCK_S):
        errors.append(
            f"execution_policy.max_wall_clock_s must be in (0, {ONE_DAY_MAX_WALL_CLOCK_S}], got {wall_s!r}"
        )

    if exec_pol.get("low_medium_skill_elimination_allowed") is not False:
        errors.append("execution_policy.low_medium_skill_elimination_allowed must be false")

    if exec_pol.get("never_force_winner_on_deadline") is not True:
        errors.append("execution_policy.never_force_winner_on_deadline must be true")

    return errors


def _extract_four_keys(
    datasets: list[Mapping[str, Any]],
    *,
    stage_label: str,
) -> tuple[set[str], set[str], set[str], set[str]]:
    ids: set[str] = set()
    ext_ids: set[str] = set()
    data_ids: set[str] = set()
    families: set[str] = set()

    for idx, d in enumerate(datasets):
        if not isinstance(d, Mapping):
            raise OneDayValidationError(f"{stage_label} dataset entry at index {idx} must be a mapping.")

        ds_id = d.get("dataset_id")
        ext_id = d.get("external_id")
        oml_did = d.get("openml_data_id")
        fam = d.get("dataset_family_key")

        if not ds_id or not str(ds_id).strip():
            raise OneDayValidationError(f"{stage_label} dataset[{idx}] missing dataset_id.")
        if not ext_id or not str(ext_id).strip():
            raise OneDayValidationError(f"{stage_label} dataset {ds_id!r} missing external_id.")
        if oml_did is None or isinstance(oml_did, bool) or str(oml_did).strip() == "":
            raise OneDayValidationError(f"{stage_label} dataset {ds_id!r} missing openml_data_id.")
        if not fam or not str(fam).strip():
            raise OneDayValidationError(f"{stage_label} dataset {ds_id!r} missing dataset_family_key.")

        s_id = str(ds_id).strip()
        s_ext = str(ext_id).strip()
        s_did = str(oml_did).strip()
        s_fam = str(fam).strip()

        if s_id in ids:
            raise OneDayValidationError(f"Duplicate dataset_id {s_id!r} detected inside {stage_label}.")
        if s_ext in ext_ids:
            raise OneDayValidationError(f"Duplicate external_id {s_ext!r} detected inside {stage_label}.")
        if s_did in data_ids:
            raise OneDayValidationError(f"Duplicate openml_data_id {s_did!r} detected inside {stage_label}.")
        if s_fam in families:
            raise OneDayValidationError(f"Duplicate dataset_family_key {s_fam!r} detected inside {stage_label}.")

        ids.add(s_id)
        ext_ids.add(s_ext)
        data_ids.add(s_did)
        families.add(s_fam)

    return ids, ext_ids, data_ids, families


def validate_one_day_campaign_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate a GC2 One-Day campaign specification and return a validated summary dict."""
    if not isinstance(spec, Mapping):
        raise OneDayValidationError("One-Day campaign spec must be a mapping.")

    if str(spec.get("protocol_version")) != GC2_ONE_DAY_PROTOCOL_VERSION:
        raise OneDayValidationError(
            f"protocol_version must be {GC2_ONE_DAY_PROTOCOL_VERSION!r}, got {spec.get('protocol_version')!r}"
        )

    entrants = list(spec.get("entrants_main_track") or [])
    if not all(isinstance(e, str) and e.strip() for e in entrants):
        raise OneDayValidationError("entrants_main_track must contain non-empty string entrant IDs.")
    if len(set(entrants)) != len(entrants):
        raise OneDayValidationError("Duplicate entrant IDs in entrants_main_track.")
    if len(entrants) < 2:
        raise OneDayValidationError(f"At least 2 Main Track entrants required, got {len(entrants)}.")

    cap_cfg = spec.get("budget_cap") or {}
    if isinstance(cap_cfg, Mapping) and "n_entrants" in cap_cfg:
        if not _is_strict_int(cap_cfg["n_entrants"]) or int(cap_cfg["n_entrants"]) != len(entrants):
            raise OneDayValidationError(
                f"budget_cap.n_entrants ({cap_cfg.get('n_entrants')!r}) must match entrants_main_track count ({len(entrants)})."
            )

    exec_pol = spec.get("execution_policy") if isinstance(spec.get("execution_policy"), Mapping) else {}
    max_conc = exec_pol.get("max_concurrent_main_entrants", spec.get("max_concurrent_main_entrants"))
    if not _is_strict_int(max_conc) or int(max_conc) != ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS:
        raise OneDayValidationError(
            f"max_concurrent_main_entrants must be {ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS}, got {max_conc!r}"
        )

    gpu_sep = exec_pol.get("gpu_separate_track", spec.get("gpu_separate_track"))
    if gpu_sep is not True:
        raise OneDayValidationError(f"gpu_separate_track must be true, got {gpu_sep!r}")

    gpu_entrants = list(spec.get("entrants_gpu_track") or [])
    gpu_overlap = sorted(set(entrants) & set(gpu_entrants))
    if gpu_overlap:
        raise OneDayValidationError(
            f"GPU separate track entrants must not appear in entrants_main_track: {gpu_overlap}"
        )

    if "never_force_winner_on_deadline" in exec_pol and exec_pol.get("never_force_winner_on_deadline") is not True:
        raise OneDayValidationError("execution_policy.never_force_winner_on_deadline must be true.")
    if (
        "low_medium_skill_elimination_allowed" in exec_pol
        and exec_pol.get("low_medium_skill_elimination_allowed") is not False
    ):
        raise OneDayValidationError("execution_policy.low_medium_skill_elimination_allowed must be false.")

    wall_budget_s = spec.get(
        "wall_clock_budget_s",
        exec_pol.get("max_wall_clock_s", cap_cfg.get("max_wall_clock_s") if isinstance(cap_cfg, Mapping) else None),
    )
    if not _is_finite_number(wall_budget_s) or not (0.0 < float(wall_budget_s) <= ONE_DAY_MAX_WALL_CLOCK_S):
        raise OneDayValidationError(
            f"wall_clock_budget_s must be in (0, {ONE_DAY_MAX_WALL_CLOCK_S}], got {wall_budget_s!r}"
        )

    comp_errors: list[str] = []
    _validate_composite_weights(spec.get("composite_weights"), comp_errors)
    if comp_errors:
        raise OneDayValidationError("; ".join(comp_errors))

    err_ctrl = (
        spec.get("error_control")
        if isinstance(spec.get("error_control"), Mapping)
        else (
            spec.get("statistical_thresholds")
            if isinstance(spec.get("statistical_thresholds"), Mapping)
            else {}
        )
    )
    req_all = spec.get(
        "composite_requires_all_components",
        err_ctrl.get("composite_requires_all_components", True),
    )
    if req_all is not True:
        raise OneDayValidationError("composite_requires_all_components must be true (zero silent renormalization).")

    alpha_elim = err_ctrl.get("alpha_elim", spec.get("alpha_elim"))
    alpha_conf = err_ctrl.get("alpha_conf", spec.get("alpha_conf"))
    if not _is_finite_number(alpha_elim) or float(alpha_elim) <= 0.0:
        raise OneDayValidationError(f"alpha_elim must be > 0, got {alpha_elim!r}")
    if not _is_finite_number(alpha_conf) or float(alpha_conf) <= 0.0:
        raise OneDayValidationError(f"alpha_conf must be > 0, got {alpha_conf!r}")
    fwer_sum = float(alpha_elim) + float(alpha_conf)
    if fwer_sum > ONE_DAY_FWER_ALPHA + 1e-12:
        raise OneDayValidationError(f"alpha_elim + alpha_conf ({fwer_sum}) exceeds FWER cap {ONE_DAY_FWER_ALPHA}.")

    decl_fwer = err_ctrl.get("fwer_alpha", err_ctrl.get("alpha"))
    if decl_fwer is not None:
        if not _is_finite_number(decl_fwer) or not (0.0 < float(decl_fwer) <= ONE_DAY_FWER_ALPHA + 1e-12):
            raise OneDayValidationError(f"fwer_alpha must be in (0, {ONE_DAY_FWER_ALPHA}], got {decl_fwer!r}")
        if fwer_sum > float(decl_fwer) + 1e-12:
            raise OneDayValidationError(f"alpha_elim + alpha_conf ({fwer_sum}) exceeds declared fwer_alpha ({decl_fwer}).")

    if "alpha_elim_skill" in err_ctrl or "alpha_elim_reliability" in err_ctrl:
        a_sk = err_ctrl.get("alpha_elim_skill")
        a_rel = err_ctrl.get("alpha_elim_reliability")
        if not _is_finite_number(a_sk) or float(a_sk) <= 0.0:
            raise OneDayValidationError(f"alpha_elim_skill must be > 0, got {a_sk!r}")
        if not _is_finite_number(a_rel) or float(a_rel) <= 0.0:
            raise OneDayValidationError(f"alpha_elim_reliability must be > 0, got {a_rel!r}")
        if float(a_sk) + float(a_rel) > float(alpha_elim) + 1e-12:
            raise OneDayValidationError("alpha_elim_skill + alpha_elim_reliability exceeds alpha_elim.")

    rope_val = err_ctrl.get("rope_delta", err_ctrl.get("rope_norm_score_delta"))
    if rope_val is not None and (not _is_finite_number(rope_val) or abs(float(rope_val) - ONE_DAY_ROPE_DELTA) > 1e-9):
        raise OneDayValidationError(f"rope_delta must be {ONE_DAY_ROPE_DELTA}, got {rope_val!r}")

    min_comp_rate = err_ctrl.get("min_completion_rate")
    if min_comp_rate is not None and (
        not _is_finite_number(min_comp_rate) or not (ONE_DAY_MIN_COMPLETION_RATE <= float(min_comp_rate) <= 1.0)
    ):
        raise OneDayValidationError(
            f"min_completion_rate must be in [{ONE_DAY_MIN_COMPLETION_RATE}, 1.0], got {min_comp_rate!r}"
        )

    min_cov = err_ctrl.get("min_paired_coverage")
    if min_cov is not None and (
        not _is_finite_number(min_cov) or not (ONE_DAY_MIN_PAIRED_COVERAGE <= float(min_cov) <= 1.0)
    ):
        raise OneDayValidationError(
            f"min_paired_coverage must be in [{ONE_DAY_MIN_PAIRED_COVERAGE}, 1.0], got {min_cov!r}"
        )

    if "fidelity_budgets_s" in spec:
        fb_errors: list[str] = []
        _validate_fidelity_budgets(spec.get("fidelity_budgets_s"), fb_errors)
        if fb_errors:
            raise OneDayValidationError("; ".join(fb_errors))

    if "resource_policy_by_fidelity" in spec:
        rp_errors: list[str] = []
        _validate_resource_policy_by_fidelity(spec.get("resource_policy_by_fidelity"), rp_errors)
        if rp_errors:
            raise OneDayValidationError("; ".join(rp_errors))

    stages = spec.get("stages")
    if not isinstance(stages, Mapping):
        raise OneDayValidationError("Campaign spec must contain a 'stages' mapping.")

    sa = stages.get("stage_a_screening") or stages.get("stage_a_exploration")
    sb = stages.get("stage_b_confirmatory") or stages.get("stage_b_confirmation")
    if not isinstance(sa, Mapping) or not isinstance(sb, Mapping):
        raise OneDayValidationError("stages must define both Phase 1 (stage_a_screening) and Phase 2 (stage_b_confirmatory).")

    sa_datasets = list(sa.get("datasets") or [])
    sb_datasets = list(sb.get("datasets") or [])
    if not sa_datasets or not sb_datasets:
        raise OneDayValidationError("Both Stage A (E) and Stage B (C) must contain non-empty datasets lists.")

    if "n_datasets" in sa and (not _is_strict_int(sa["n_datasets"]) or int(sa["n_datasets"]) != len(sa_datasets)):
        raise OneDayValidationError(f"Stage A dataset count {len(sa_datasets)} != n_datasets {sa.get('n_datasets')!r}")
    if "n_datasets" in sb and (not _is_strict_int(sb["n_datasets"]) or int(sb["n_datasets"]) != len(sb_datasets)):
        raise OneDayValidationError(f"Stage B dataset count {len(sb_datasets)} != n_datasets {sb.get('n_datasets')!r}")

    min_conf_ds = exec_pol.get(
        "min_confirmation_datasets",
        err_ctrl.get("min_confirmation_datasets", ONE_DAY_MIN_CONFIRMATION_DATASETS),
    )
    if not _is_strict_int(min_conf_ds) or int(min_conf_ds) < ONE_DAY_MIN_CONFIRMATION_DATASETS:
        raise OneDayValidationError(
            f"min_confirmation_datasets must be >= {ONE_DAY_MIN_CONFIRMATION_DATASETS}, got {min_conf_ds!r}"
        )
    if len(sb_datasets) < int(min_conf_ds):
        raise OneDayValidationError(
            f"Stage B confirmation pool size ({len(sb_datasets)}) < min_confirmation_datasets ({min_conf_ds})."
        )

    sa_ids, sa_ext, sa_did, sa_fam = _extract_four_keys(sa_datasets, stage_label="Stage A")
    sb_ids, sb_ext, sb_did, sb_fam = _extract_four_keys(sb_datasets, stage_label="Stage B")

    id_overlap = sorted(sa_ids & sb_ids)
    if id_overlap:
        raise OneDayValidationError(f"Stage A and Stage B must be disjoint on dataset_id; overlap={id_overlap}")
    ext_overlap = sorted(sa_ext & sb_ext)
    if ext_overlap:
        raise OneDayValidationError(f"Stage A and Stage B must be disjoint on external_id; overlap={ext_overlap}")
    did_overlap = sorted(sa_did & sb_did)
    if did_overlap:
        raise OneDayValidationError(f"Stage A and Stage B must be disjoint on openml_data_id; overlap={did_overlap}")
    fam_overlap = sorted(sa_fam & sb_fam)
    if fam_overlap:
        raise OneDayValidationError(
            f"Stage A and Stage B must be disjoint on dataset_family_key; overlap={fam_overlap}"
        )

    sa_seeds_raw = list(sa.get("seeds") or [])
    sb_seeds_raw = list(sb.get("seeds") or [])
    if len(sa_seeds_raw) < 2 or len(sb_seeds_raw) < 2:
        raise OneDayValidationError("Stage A (E) and Stage B (C) each require at least 2 seeds.")
    if not all(_is_strict_int(s) for s in sa_seeds_raw) or not all(_is_strict_int(s) for s in sb_seeds_raw):
        raise OneDayValidationError("Stage A and Stage B seeds must all be integers.")
    sa_seeds = [int(s) for s in sa_seeds_raw]
    sb_seeds = [int(s) for s in sb_seeds_raw]
    if len(set(sa_seeds)) != len(sa_seeds) or len(set(sb_seeds)) != len(sb_seeds):
        raise OneDayValidationError("Duplicate seeds within Stage A or Stage B are forbidden.")
    seed_overlap = sorted(set(sa_seeds) & set(sb_seeds))
    if seed_overlap:
        raise OneDayValidationError(f"Stage A and Stage B seeds must be strictly disjoint; overlap={seed_overlap}")

    for stage_label, st_obj, ds_list in (("Stage A", sa, sa_datasets), ("Stage B", sb, sb_datasets)):
        strat = st_obj.get("stratification") or {}
        if strat:
            expected_sum = sum(int(v) for v in strat.values())
            if expected_sum != len(ds_list):
                raise OneDayValidationError(f"{stage_label} stratification sum ({expected_sum}) != {len(ds_list)}")
            for cat_name, cat_count in strat.items():
                actual = sum(1 for d in ds_list if d.get("category") == cat_name)
                if actual != int(cat_count):
                    raise OneDayValidationError(
                        f"{stage_label} category {cat_name!r}: expected {cat_count}, got {actual}"
                    )

    sc_count = 0
    if "stage_c_robustness" in stages:
        sc = stages.get("stage_c_robustness") or {}
        sc_conds = list(sc.get("conditions") or [])
        if (
            not _is_strict_int(sc.get("n_conditions"))
            or len(sc_conds) != int(sc["n_conditions"])
            or len(sc_conds) != ONE_DAY_STAGE_C_CONDITIONS_COUNT
        ):
            raise OneDayValidationError(
                f"Stage C requires exactly {ONE_DAY_STAGE_C_CONDITIONS_COUNT} conditions, got {len(sc_conds)}"
            )
        sc_count = len(sc_conds)

    sd_count = 0
    if "stage_d_independent_replay" in stages:
        sd = stages.get("stage_d_independent_replay") or {}
        sd_cases = list(sd.get("cases") or [])
        if (
            not _is_strict_int(sd.get("n_cases_per_entrant"))
            or len(sd_cases) != int(sd["n_cases_per_entrant"])
            or len(sd_cases) < 1
        ):
            raise OneDayValidationError("Stage D independent replay cases count mismatch.")
        sd_count = len(sd_cases)

    if "contingency_policy" in spec:
        cont_policy = spec.get("contingency_policy") or {}
        if cont_policy.get("auto_consume", False) is not False:
            raise OneDayValidationError("contingency_policy.auto_consume must be false.")
        allowed_classes = {str(x) for x in cont_policy.get("allowed_failure_classes", ())}
        valid_contingency_names = {c.value for c in ALLOWED_CONTINGENCY_FAILURE_CLASSES}
        unknown_allowed = sorted(allowed_classes - valid_contingency_names)
        if unknown_allowed:
            raise OneDayValidationError(
                f"Unrecognized or forbidden contingency failure classes allowed: {unknown_allowed}"
            )
        for bad in ("MODEL_FAILURE", "TIMEOUT", "BUDGET_OVERRUN", "SELECTIVE_RERUN"):
            if bad in allowed_classes:
                raise OneDayValidationError(f"Forbidden contingency failure class allowed: {bad}")

    return {
        "valid": True,
        "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
        "n_entrants": len(entrants),
        "n_gpu_track_entrants": len(gpu_entrants),
        "max_concurrent_main_entrants": int(max_conc),
        "gpu_separate_track": True,
        "wall_clock_budget_s": float(wall_budget_s),
        "fwer_alpha": float(decl_fwer) if decl_fwer is not None else ONE_DAY_FWER_ALPHA,
        "alpha_elim": float(alpha_elim),
        "alpha_conf": float(alpha_conf),
        "stage_a_datasets": len(sa_datasets),
        "stage_b_datasets": len(sb_datasets),
        "stage_a_seeds": sa_seeds,
        "stage_b_seeds": sb_seeds,
        "stage_c_conditions": sc_count,
        "stage_d_cases": sd_count,
        "disjointness_verified": True,
    }


__all__ = [
    "FidelityLevel",
    "GC2_ONE_DAY_MISSION_ID",
    "GC2_ONE_DAY_PROTOCOL_VERSION",
    "ONE_DAY_ALPHA_CONF",
    "ONE_DAY_ALPHA_ELIM",
    "ONE_DAY_ALPHA_ELIM_RELIABILITY",
    "ONE_DAY_ALPHA_ELIM_SKILL",
    "ONE_DAY_COMPOSITE_WEIGHTS",
    "ONE_DAY_FIDELITY_BUDGETS_S",
    "ONE_DAY_FWER_ALPHA",
    "ONE_DAY_MAX_COMPLETION_DEFICIT",
    "ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS",
    "ONE_DAY_MAX_WALL_CLOCK_S",
    "ONE_DAY_MIN_COMPLETION_RATE",
    "ONE_DAY_MIN_CONFIRMATION_DATASETS",
    "ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM",
    "ONE_DAY_MIN_LOW_HARD_WALL_GRACE_S",
    "ONE_DAY_MIN_PAIRED_COVERAGE",
    "ONE_DAY_RESOURCE_POLICY_BY_FIDELITY",
    "ONE_DAY_ROPE_DELTA",
    "ONE_DAY_STAGE_C_CONDITIONS_COUNT",
    "OneDayValidationError",
    "OneDayVerdict",
    "get_one_day_fidelity_budget_s",
    "get_one_day_tier_resource_policy",
    "load_one_day_spec_file",
    "validate_one_day_campaign_spec",
    "validate_one_day_protocol_spec",
]
