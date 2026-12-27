"""Lawful, Rule-Compliant Competition & Kaggle Readiness Layer.

Provides schema-strict submission validation, deterministic CSV export, and explicit
compliance/leakage checklists. Does NOT bypass competition rules, touch hidden labels,
or claim unimplemented neural modalities are ready.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Sequence

from amde_v75.core import ValidationError

COMPETITION_TASK_SUPPORT: dict[str, str] = {
    "tabular_classification": "READY_CLASSIC_CPU",
    "tabular_regression": "READY_CLASSIC_CPU",
    "time_series_forecasting": "VALIDATED_CPU_BASELINE_NEURAL_DEFERRED",
    "ranking_recommendation": "VALIDATED_CPU_BASELINE",
    "survival_analysis_research_only": "VALIDATED_CPU_BASELINE_NO_CLINICAL_CLAIM",
    "image_classification": "LIGHTWEIGHT_CPU_BASELINE_NEURAL_DEFERRED",
    "text_classification": "LIGHTWEIGHT_CPU_BASELINE_NEURAL_DEFERRED",
    "audio_video_3d_4d": "CONTRACT_ONLY_NEURAL_DEFERRED",
}


def validate_submission_file(
    submission_path: str | Path,
    *,
    expected_id_col: str,
    expected_pred_cols: Sequence[str],
    expected_ids: Sequence[str] | None = None,
    expected_rows: int | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
) -> dict[str, Any]:
    """Validate competition CSV submission for header, IDs, duplicates, row count, NaN/Inf, and bounds."""
    path = Path(submission_path)
    if not path.is_file():
        raise FileNotFoundError(f"Submission file not found: {path}")
    errors: list[str] = []
    expected_header = [expected_id_col, *expected_pred_cols]
    seen_ids: set[str] = set()
    ids_out: list[str] = []
    rows = 0

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header != expected_header:
            errors.append(f"header_mismatch:expected={expected_header}:actual={header}")
            return {"valid": False, "path": str(path), "rows": 0, "errors": errors}
        for line_no, row in enumerate(reader, start=2):
            rows += 1
            if len(row) != len(expected_header):
                errors.append(f"row_{line_no}_width:{len(row)}!={len(expected_header)}")
                continue
            rid = row[0]
            if not rid:
                errors.append(f"row_{line_no}_empty_id")
            if rid in seen_ids:
                errors.append(f"row_{line_no}_duplicate_id:{rid}")
            seen_ids.add(rid)
            ids_out.append(rid)
            for ci, raw_val in enumerate(row[1:], start=1):
                try:
                    val = float(raw_val)
                except ValueError:
                    errors.append(f"row_{line_no}_col_{ci}_non_numeric:{raw_val!r}")
                    continue
                if not math.isfinite(val):
                    errors.append(f"row_{line_no}_col_{ci}_non_finite:{raw_val!r}")
                if min_value is not None and val < min_value:
                    errors.append(f"row_{line_no}_col_{ci}_below_min:{val}<{min_value}")
                if max_value is not None and val > max_value:
                    errors.append(f"row_{line_no}_col_{ci}_above_max:{val}>{max_value}")

    if expected_rows is not None and rows != expected_rows:
        errors.append(f"row_count_mismatch:{rows}!={expected_rows}")
    if expected_ids is not None and ids_out != list(expected_ids):
        errors.append("id_order_or_membership_mismatch")

    return {"valid": not errors, "path": str(path), "rows": rows, "errors": errors[:50], "error_count": len(errors)}


def write_validated_submission_csv(
    out_path: str | Path,
    *,
    id_col: str,
    ids: Sequence[str],
    pred_col: str,
    preds: Sequence[float],
    min_value: float | None = None,
    max_value: float | None = None,
) -> dict[str, Any]:
    if len(ids) != len(preds) or not ids:
        raise ValidationError("ids and preds must be non-empty and equal length")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([id_col, pred_col])
            for rid, pv in zip(ids, preds, strict=True):
                fv = float(pv)
                if not math.isfinite(fv):
                    raise ValidationError(f"Non-finite prediction rejected for id={rid!r}: {fv!r}")
                w.writerow([rid, repr(fv)])
        check = validate_submission_file(
            tmp_path,
            expected_id_col=id_col,
            expected_pred_cols=[pred_col],
            expected_ids=ids,
            expected_rows=len(ids),
            min_value=min_value,
            max_value=max_value,
        )
        if not check["valid"]:
            raise ValidationError(f"Generated submission failed validation: {check['errors']}")
        tmp_path.replace(path)
        return check
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def competition_compliance_checklist() -> dict[str, Any]:
    return {
        "task_support": COMPETITION_TASK_SUPPORT,
        "mandatory_checks": [
            "Read official competition eligibility, age, team, and submission rules before participating.",
            "Verify exact evaluation metric direction and alignment with CV metric.",
            "Audit duplicate/group/temporal leakage (enforce GroupKFold / PR-003).",
            "Do not use unauthorized external data or private third-party solutions.",
            "Do not tune thresholds repeatedly against public leaderboard feedback.",
            "Preserve seed, dataset SHA-256, code commit, and submission validation receipt.",
        ],
    }
