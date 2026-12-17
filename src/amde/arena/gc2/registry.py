"""GC2 competitor registry validation, equal-rules eligibility checker, and AMDE V7.1 adapter."""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Mapping

import numpy as np

from ..adapters.automl.base import AutoMLFitResult
from .protocol import CompetitorTrack, FailureClass


REQUIRED_MAIN_TRACK_TASKS = frozenset({"binary", "multiclass", "regression"})
DISQUALIFYING_LICENSES = frozenset({"proprietary", "proprietary-eula", "unknown", "enterprise-gated"})


def validate_competitor_registry(registry_data: Mapping[str, Any], schema_data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate competitor registry against Draft 2020-12 JSON Schema and uniqueness invariants."""
    import jsonschema

    validator = jsonschema.Draft202012Validator(dict(schema_data))
    schema_errors = [err.message for err in sorted(validator.iter_errors(dict(registry_data)), key=lambda e: list(e.path))]
    if schema_errors:
        raise ValueError(f"Registry schema validation failed: {schema_errors[0]}")

    entrants = list(registry_data.get("entrants") or [])
    ids = [str(e["entrant_id"]) for e in entrants]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate entrant_id detected in competitor registry.")

    evaluated = [evaluate_entrant_eligibility(e) for e in entrants]
    eligible_main = [r for r in evaluated if r["computed_eligible_main_track"]]
    return {
        "valid": True,
        "total_entrants": len(entrants),
        "eligible_main_track_count": len(eligible_main),
        "eligible_main_track_ids": [r["entrant_id"] for r in eligible_main],
        "evaluations": evaluated,
    }


def evaluate_entrant_eligibility(entrant: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Main Track eligibility under identical objective rules for AMDE and external systems."""
    reasons: list[str] = []
    eid = str(entrant.get("entrant_id", ""))
    track = str(entrant.get("track", ""))
    tasks = set(entrant.get("supported_tasks") or [])
    lic = str(entrant.get("license_spdx", "")).strip().lower()
    maint = str(entrant.get("maintenance_status", "")).strip().lower()
    offline = bool(entrant.get("offline_feasible", False))
    declared_status = str(entrant.get("eligibility_status", ""))

    if track != CompetitorTrack.MAIN_COMPLETE_AUTOML.value:
        reasons.append(f"Assigned to separate track {track!r}, not {CompetitorTrack.MAIN_COMPLETE_AUTOML.value!r}.")
    if not REQUIRED_MAIN_TRACK_TASKS.issubset(tasks):
        missing = sorted(REQUIRED_MAIN_TRACK_TASKS - tasks)
        reasons.append(f"Missing required Main Track tasks: {missing}")
    if lic in DISQUALIFYING_LICENSES or "eula" in lic:
        reasons.append(f"License {entrant.get('license_spdx')!r} violates open/non-gated reproducibility rule.")
    if not offline:
        reasons.append("System is not offline-feasible under --network=none.")
    if maint != "active":
        reasons.append(f"Maintenance status {maint!r} is not 'active'.")
    if not entrant.get("pinned_version") or str(entrant.get("container_image_spec", "")) == "none":
        reasons.append("Missing pinned version or container image specification.")
    adapter_path = str(entrant.get("adapter_class", ""))
    if track == CompetitorTrack.MAIN_COMPLETE_AUTOML.value:
        if not adapter_path or adapter_path == "none" or "." not in adapter_path:
            reasons.append(f"Missing implementable adapter_class: {adapter_path!r}")
        else:
            import importlib

            try:
                mod_name, cls_name = adapter_path.rsplit(".", 1)
                mod = importlib.import_module(mod_name)
                if not hasattr(mod, cls_name):
                    reasons.append(f"Adapter symbol {adapter_path!r} does not exist.")
            except Exception as exc:
                reasons.append(f"Adapter import failed for {adapter_path!r}: {exc}")

    computed_eligible = len(reasons) == 0
    if declared_status == "ELIGIBLE" and not computed_eligible:
        raise ValueError(f"Entrant {eid!r} declared ELIGIBLE but failed objective checks: {reasons}")
    if computed_eligible and declared_status != "ELIGIBLE":
        raise ValueError(f"Entrant {eid!r} passed all Main Track checks but declared {declared_status!r}")

    return {
        "entrant_id": eid,
        "track": track,
        "declared_status": declared_status,
        "computed_eligible_main_track": computed_eligible,
        "reasons": reasons,
    }


def measure_peak_rss_mb() -> float:
    """Measure process peak resident set / working set memory in MiB cross-platform."""
    try:
        import psutil  # type: ignore

        mem = psutil.Process(os.getpid()).memory_info()
        # Windows exposes peak_wset; Linux/macOS fall back to resource.getrusage or rss
        peak_bytes = getattr(mem, "peak_wset", None)
        if peak_bytes is not None and peak_bytes > 0:
            return round(float(peak_bytes) / (1024.0 * 1024.0), 3)
        if sys.platform != "win32":
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS ru_maxrss is bytes, Linux ru_maxrss is KiB
            divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            if ru > 0:
                return round(float(ru) / divisor, 3)
        return round(float(mem.rss) / (1024.0 * 1024.0), 3)
    except Exception:
        return 0.0


class AMDEv71AutoMLAdapter:
    """Equal-rules adapter for AMDE V7.1 (AMDEClassifier + AMDERegressor).

    Fits strictly on `(X_train, y_train)` without access to `X_test` or `y_test`,
    enforcing the same budget, seed, and telemetry contract as external entrants.
    """

    entrant_id = "amde_v7_1_automl"

    def run_task(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "compute_budget",
    ) -> AutoMLFitResult:
        from amde import __version__ as _amde_version
        import amde.wrapper as _amde_wrapper
        from amde.v6.scheduler import scoped_thread_limits
        from amde.wrapper import AMDEClassifier, AMDERegressor

        wrapper_file = str(getattr(_amde_wrapper, "__file__", "") or "")
        if "site-packages" in wrapper_file or "dist-packages" in wrapper_file:
            try:
                import importlib.metadata as _ilm

                pkg_version = _ilm.version("amde-automl")
            except Exception:
                pkg_version = str(_amde_version or "7.1.1")
        else:
            pkg_version = str(_amde_version or "7.1.1")

        t0 = time.perf_counter()
        cpu0 = time.process_time()
        eff_budget = max(2, int(round(time_budget_s)))
        eff_evals = None if budget_protocol == "compute_budget" else max(2, int(max_evals))

        try:
            with scoped_thread_limits(max(1, int(max_workers))):
                if task_type == "regression":
                    est = AMDERegressor(
                        time_budget=eff_budget,
                        max_evaluations=eff_evals,
                        seed=int(seed),
                        holdout_size=0.0,
                        verbose=0,
                    )
                elif task_type in ("binary", "multiclass"):
                    est = AMDEClassifier(
                        time_budget=eff_budget,
                        max_evaluations=eff_evals,
                        seed=int(seed),
                        holdout_size=0.0,
                        verbose=0,
                    )
                else:
                    return AutoMLFitResult(
                        entrant_id=self.entrant_id,
                        status="unsupported_task",
                        train_time_s=0.0,
                        inference_time_s=0.0,
                        peak_rss_mb=measure_peak_rss_mb(),
                        eval_trials=0,
                        error=f"Unsupported task_type: {task_type!r}",
                        metadata={"failure_class": FailureClass.UNSUPPORTED_TASK.value},
                    )

                est.fit(X_train, y_train)
            train_time_s = round(time.perf_counter() - t0, 4)

            t_inf0 = time.perf_counter()
            y_test_pred = np.asarray(est.predict(X_test))
            y_test_proba = None
            if task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"):
                p = np.asarray(est.predict_proba(X_test), dtype=np.float64)
                if p.ndim == 2:
                    y_test_proba = p
            inf_time_s = round(time.perf_counter() - t_inf0, 5)
            cpu_time_s = round(time.process_time() - cpu0, 4)

            y_val_pred = np.asarray(est.predict(X_val)) if len(X_val) > 0 else None
            y_val_proba = None
            if y_val_pred is not None and task_type in ("binary", "multiclass") and hasattr(est, "predict_proba"):
                vp = np.asarray(est.predict_proba(X_val), dtype=np.float64)
                if vp.ndim == 2:
                    y_val_proba = vp

            ledger = getattr(est, "budget_ledger_", None) or {}
            n_trials = int(ledger.get("evaluations_completed", 1) or 1)
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="ok",
                train_time_s=train_time_s,
                inference_time_s=inf_time_s,
                peak_rss_mb=measure_peak_rss_mb(),
                y_val_pred=y_val_pred,
                y_val_proba=y_val_proba,
                y_test_pred=y_test_pred,
                y_test_proba=y_test_proba,
                eval_trials=n_trials,
                metadata={
                    "package_name": "amde-automl",
                    "package_version": pkg_version,
                    "python_version": sys.version.split()[0],
                    "max_workers": int(max_workers),
                    "budget_protocol": budget_protocol,
                    "cpu_time_s": cpu_time_s,
                    "ledger_sha256": getattr(est, "ledger_sha256_", None),
                },
            )
        except Exception as exc:
            return AutoMLFitResult(
                entrant_id=self.entrant_id,
                status="failed",
                train_time_s=round(time.perf_counter() - t0, 4),
                inference_time_s=0.0,
                peak_rss_mb=measure_peak_rss_mb(),
                eval_trials=0,
                error=f"{type(exc).__name__}: {exc}",
                metadata={"failure_class": FailureClass.MODEL_FAILURE.value},
            )
