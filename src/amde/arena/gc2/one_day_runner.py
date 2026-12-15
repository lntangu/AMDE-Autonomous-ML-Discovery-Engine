"""GC2 One-Day Championship (2.1.0-one-day) budget enforcer, preflight validator, and campaign runner."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from amde.arena.adapters.automl.base import AutoMLFitResult
from amde.arena.artifacts.hashing import safe_json_loads
from amde.arena.artifacts.manifest import write_immutable_run_bundle
from amde.arena.protocol import RunOfficiality

from .adapters import build_gc2_adapter
from .budget import BudgetExceededError, BudgetValidationError
from .confirmation import evaluate_one_day_confirmation
from .contextual import ContextualDatasetScheduler, extract_training_context
from .feasibility import model_24h_feasibility
from .multifidelity import MultiFidelityRacer
from .one_day_protocol import (
    FidelityLevel,
    GC2_ONE_DAY_PROTOCOL_VERSION,
    ONE_DAY_ALPHA_CONF,
    ONE_DAY_ALPHA_ELIM_RELIABILITY,
    ONE_DAY_ALPHA_ELIM_SKILL,
    ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS,
    ONE_DAY_MAX_WALL_CLOCK_S,
    ONE_DAY_MIN_COMPLETION_RATE,
    ONE_DAY_MIN_CONFIRMATION_DATASETS,
    ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM,
    ONE_DAY_MIN_PAIRED_COVERAGE,
    ONE_DAY_ROPE_DELTA,
    ONE_DAY_STAGE_C_CONDITIONS_COUNT,
    OneDayValidationError,
    get_one_day_fidelity_budget_s,
    get_one_day_tier_resource_policy,
    load_one_day_spec_file,
    validate_one_day_campaign_spec,
    validate_one_day_protocol_spec,
)
from .protocol import (
    ALLOWED_CONTINGENCY_FAILURE_CLASSES,
    CampaignStage,
    DataOfficiality,
    FailureClass,
    RecordOutcomeKind,
    RunLifecycleState,
)
from .sequential_bai import SequentialBAIEngine
from .statistics import evaluate_gc2_predictions
from .store import ObservatoryStore, scrub_secrets


class ExecutionMode(str, Enum):
    """Supported execution modes for AMDE GC2 One-Day Championship."""

    OFFICIAL_SANDBOXED = DataOfficiality.OFFICIAL_SANDBOXED.value
    DEMO_NON_OFFICIAL = DataOfficiality.DEMO_NON_OFFICIAL.value


_DEFAULT_STAGE_C_CONDITIONS: tuple[dict[str, str], ...] = (
    {"condition_id": "missing_values_mcar_mar_30pct"},
    {"condition_id": "class_imbalance_10_to_1"},
    {"condition_id": "label_noise_10pct_train_only"},
    {"condition_id": "outliers_5pct_8iqr_train_only"},
    {"condition_id": "high_dimensional_plus500_noise"},
    {"condition_id": "high_cardinality_1000_levels"},
    {"condition_id": "near_duplicate_15pct_jitter"},
    {"condition_id": "distribution_shift_covariate"},
)

_DEFAULT_STAGE_D_CASES: tuple[str, ...] = (
    "clean_worker_replay_iid_classification",
    "clean_worker_replay_iid_regression",
    "clean_worker_replay_beyond_iid_temporal",
)

_HONEST_HOLDOUT_STATUS = "PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED"


def _coerce_fidelity(fidelity: FidelityLevel | str) -> FidelityLevel:
    if isinstance(fidelity, FidelityLevel):
        return fidelity
    raw = fidelity.value if isinstance(fidelity, Enum) else fidelity
    return FidelityLevel(str(raw).strip().lower())


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_staging_dir() -> Path:
    env = os.environ.get("GC2_STAGING_DIR")
    if env:
        return Path(env)
    return Path.home() / "Downloads" / "AMDE_GC2_STAGED_DATA"


def _current_head_sha(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or None
    except Exception:
        return None


def _sample_process_telemetry(*, elapsed_s: float, budget_s: float) -> dict[str, Any]:
    rss_mb: float | None = None
    cpu_pct: float | None = None
    try:
        import psutil  # lazy optional dependency import

        proc = psutil.Process(os.getpid())
        rss_mb = round(float(proc.memory_info().rss) / (1024.0 * 1024.0), 2)
        cpu_pct = round(float(proc.cpu_percent(interval=None)), 2)
    except Exception:
        pass
    return {
        "cpu_pct": cpu_pct,
        "ram_mb": rss_mb,
        # GPU readings are unavailable here. Never serialize an unmeasured zero as telemetry.
        "gpu_pct": None,
        "vram_mb": None,
        "telemetry_scope": "orchestrator_process_only",
        "elapsed_s": round(float(elapsed_s), 3),
        "budget_s": round(float(budget_s), 3),
    }


def _resolve_adapter_failure_class(status: str, metadata: Mapping[str, Any] | None) -> str:
    raw = str((metadata or {}).get("failure_class") or "").strip()
    if raw:
        try:
            return FailureClass(raw).value
        except ValueError:
            pass
    mapping = {
        "unsupported_task": FailureClass.UNSUPPORTED_TASK.value,
        "timeout": FailureClass.TIMEOUT.value,
        "oom": FailureClass.ENTRANT_OOM.value,
        "invalid_artifact": FailureClass.INVALID_ARTIFACT.value,
        "unavailable_external_access": FailureClass.INSTALL_FAILURE.value,
        "cancelled": FailureClass.CANCELLED.value,
    }
    return mapping.get(str(status).lower(), FailureClass.MODEL_FAILURE.value)


def _resolve_metric_failure_class(metrics: Mapping[str, Any] | None) -> str:
    raw = str((metrics or {}).get("failure_class") or "").strip()
    if raw:
        try:
            return FailureClass(raw).value
        except ValueError:
            pass
    if str((metrics or {}).get("status") or "") == "missing_probabilities":
        return FailureClass.MISSING_PROBABILITIES.value
    return FailureClass.INVALID_ARTIFACT.value


@dataclass(frozen=True)
class OneDayAttemptAuthorization:
    """Authorization receipt issued by OneDayBudgetEnforcer."""

    attempt_index: int
    stage: str
    fidelity: str
    is_contingency: bool
    remaining_total: int
    remaining_contingency: int
    remaining_wall_clock_s: float
    reserved_phase2_s: float


class OneDayBudgetEnforcer:
    """Fail-closed budget, concurrency, and Phase-2 wall-clock reservation enforcer for One-Day GC2.

    Keys attempts by ``(stage, fidelity, entrant_id, dataset_id, seed)`` so ``low``, ``medium``,
    and ``high`` evaluations on the same ``(stage, entrant_id, dataset_id, seed)`` never collide.
    """

    def __init__(
        self,
        *,
        max_wall_clock_s: float = ONE_DAY_MAX_WALL_CLOCK_S,
        max_concurrent_main_entrants: int = ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS,
        max_total_executions: int = 1367,
        scheduled_cap: int = 1350,
        contingency_reserve: int = 17,
        phase2_reservation_fraction_floor: float = 0.45,
        min_confirm_datasets: int = ONE_DAY_MIN_CONFIRMATION_DATASETS,
        n_confirm_seeds: int = 2,
        est_confirm_step_s: float | None = None,
        stage_cd_reserve_s: float | None = None,
        default_n_survivors: int = 2,
        deadline_flush_buffer_s: float = 0.0,
        track_real_clock: bool = True,
    ) -> None:
        wall_cap = float(max_wall_clock_s)
        if not math.isfinite(wall_cap) or wall_cap <= 0.0 or wall_cap > ONE_DAY_MAX_WALL_CLOCK_S:
            raise OneDayValidationError(
                f"max_wall_clock_s must be in (0, {ONE_DAY_MAX_WALL_CLOCK_S}], got {max_wall_clock_s!r}"
            )
        if isinstance(max_concurrent_main_entrants, bool) or int(max_concurrent_main_entrants) != ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS:
            raise OneDayValidationError(
                f"max_concurrent_main_entrants must be {ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS}, got {max_concurrent_main_entrants!r}"
            )
        if int(scheduled_cap) + int(contingency_reserve) > int(max_total_executions):
            raise BudgetValidationError("scheduled_cap + contingency_reserve exceeds max_total_executions")
        frac_floor = float(phase2_reservation_fraction_floor)
        if not math.isfinite(frac_floor) or not (0.45 <= frac_floor <= 1.0):
            raise OneDayValidationError(
                f"phase2_reservation_fraction_floor must be in [0.45, 1.0], got {phase2_reservation_fraction_floor!r}"
            )
        if int(min_confirm_datasets) < ONE_DAY_MIN_CONFIRMATION_DATASETS:
            raise OneDayValidationError(
                f"min_confirm_datasets must be >= {ONE_DAY_MIN_CONFIRMATION_DATASETS}, got {min_confirm_datasets!r}"
            )

        self.max_wall_clock_s = wall_cap
        self.max_concurrent_main_entrants = int(max_concurrent_main_entrants)
        self.max_total_executions = int(max_total_executions)
        self.scheduled_cap = int(scheduled_cap)
        self.contingency_reserve = int(contingency_reserve)
        self.phase2_reservation_fraction_floor = frac_floor
        self.min_confirm_datasets = int(min_confirm_datasets)
        self.n_confirm_seeds = max(1, int(n_confirm_seeds))
        self.default_n_survivors = max(1, int(default_n_survivors))
        self.deadline_flush_buffer_s = max(0.0, float(deadline_flush_buffer_s))
        self.track_real_clock = bool(track_real_clock)

        if est_confirm_step_s is None:
            self.est_confirm_step_s = 120.0 if wall_cap >= 36000.0 else 0.0
        else:
            self.est_confirm_step_s = max(0.0, float(est_confirm_step_s))

        if stage_cd_reserve_s is None:
            self.stage_cd_reserve_s = 2400.0 if wall_cap >= 36000.0 else 0.0
        else:
            self.stage_cd_reserve_s = max(0.0, float(stage_cd_reserve_s))

        self.scheduled_attempts = 0
        self.contingency_attempts = 0
        self.recorded_wall_clock_s = 0.0
        self._start_monotonic = time.monotonic()
        self.seen_primary_keys: set[tuple[str, str, str, str, int]] = set()
        self.audit_log: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._slot_lock = threading.Lock()
        self._active_main_entrant: str | None = None
        self.deadline_reached = False

    @property
    def total_attempts(self) -> int:
        return self.scheduled_attempts + self.contingency_attempts

    @property
    def elapsed_wall_clock_s(self) -> float:
        real_s = (time.monotonic() - self._start_monotonic) if self.track_real_clock else 0.0
        return max(self.recorded_wall_clock_s, real_s)

    def remaining_wall_clock_s(self) -> float:
        return max(0.0, self.max_wall_clock_s - self.elapsed_wall_clock_s)

    def compute_reserved_phase2_s(
        self,
        *,
        n_survivors: int | None = None,
        est_confirm_step_s: float | None = None,
        stage_cd_reserve_s: float | None = None,
    ) -> float:
        k_surv = max(1, int(n_survivors if n_survivors is not None else self.default_n_survivors))
        step_s = self.est_confirm_step_s if est_confirm_step_s is None else max(0.0, float(est_confirm_step_s))
        cd_s = self.stage_cd_reserve_s if stage_cd_reserve_s is None else max(0.0, float(stage_cd_reserve_s))
        confirm_plus_cd = float(self.min_confirm_datasets * k_surv * self.n_confirm_seeds) * step_s + cd_s
        floor_s = self.phase2_reservation_fraction_floor * self.max_wall_clock_s
        return float(max(confirm_plus_cd, floor_s))

    def should_stop_phase1_for_reserve(
        self,
        *,
        n_survivors: int | None = None,
        est_next_step_s: float = 0.0,
        est_confirm_step_s: float | None = None,
        stage_cd_reserve_s: float | None = None,
    ) -> bool:
        reserved = self.compute_reserved_phase2_s(
            n_survivors=n_survivors,
            est_confirm_step_s=est_confirm_step_s,
            stage_cd_reserve_s=stage_cd_reserve_s,
        )
        rem = self.remaining_wall_clock_s()
        return (rem - max(0.0, float(est_next_step_s))) <= reserved

    def record_wall_time(self, duration_s: float) -> float:
        dt = float(duration_s)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f"duration_s must be finite and >= 0, got {duration_s!r}")
        with self._lock:
            self.recorded_wall_clock_s += dt
            if self.elapsed_wall_clock_s >= self.max_wall_clock_s - self.deadline_flush_buffer_s:
                self.deadline_reached = True
            return self.elapsed_wall_clock_s

    @contextlib.contextmanager
    def main_track_slot(self, entrant_id: str) -> Iterator[None]:
        """Enforce max_concurrent_main_entrants == 1 (fail-closed if concurrent entrant enters)."""
        eid = str(entrant_id).strip()
        if not eid:
            raise ValueError("entrant_id must be non-empty.")
        if not self._slot_lock.acquire(blocking=False):
            raise BudgetExceededError(
                f"Single active Main Track concurrency limit (max_concurrent_main_entrants=1) violated; "
                f"{self._active_main_entrant!r} is already executing."
            )
        try:
            if self._active_main_entrant is not None:
                raise BudgetExceededError(
                    f"Single active Main Track concurrency limit violated by {eid!r}; "
                    f"active={self._active_main_entrant!r}"
                )
            self._active_main_entrant = eid
            yield
        finally:
            self._active_main_entrant = None
            self._slot_lock.release()

    def authorize_attempt(
        self,
        *,
        stage: CampaignStage | str,
        fidelity: FidelityLevel | str = FidelityLevel.HIGH,
        entrant_id: str,
        dataset_id: str,
        seed: int,
        is_retry: bool = False,
        retry_reason: FailureClass | str | None = None,
        active_survivors_count: int | None = None,
        estimated_duration_s: float = 0.0,
        est_confirm_step_s: float | None = None,
        stage_cd_reserve_s: float | None = None,
    ) -> OneDayAttemptAuthorization:
        """Authorize a single One-Day execution attempt with fidelity-aware key and wall-clock guards."""
        st = stage if isinstance(stage, CampaignStage) else CampaignStage(stage)
        fid = _coerce_fidelity(fidelity)
        eid = str(entrant_id).strip()
        ds_id = str(dataset_id).strip()
        seed_int = int(seed)
        est_s = max(0.0, float(estimated_duration_s))

        with self._lock:
            elapsed_s = self.elapsed_wall_clock_s
            rem_s = max(0.0, self.max_wall_clock_s - elapsed_s)
            effective_cap_rem = rem_s - self.deadline_flush_buffer_s
            if effective_cap_rem <= 0.0 or (elapsed_s + est_s) > (self.max_wall_clock_s - self.deadline_flush_buffer_s):
                self.deadline_reached = True
                raise BudgetExceededError(
                    f"One-Day cumulative wall-clock budget ({self.max_wall_clock_s:.1f}s) exhausted "
                    f"(elapsed={elapsed_s:.2f}s, est_next={est_s:.2f}s)."
                )

            reserved_s = self.compute_reserved_phase2_s(
                n_survivors=active_survivors_count,
                est_confirm_step_s=est_confirm_step_s,
                stage_cd_reserve_s=stage_cd_reserve_s,
            )
            if st == CampaignStage.SCREENING and (rem_s - est_s) <= reserved_s:
                raise BudgetExceededError(
                    f"Phase 1 wall-clock reservation triggered: remaining={rem_s:.2f}s "
                    f"<= reserved_phase2_s={reserved_s:.2f}s."
                )

            if self.total_attempts + 1 > self.max_total_executions:
                raise BudgetExceededError(
                    f"Campaign hard execution cap ({self.max_total_executions}) exhausted; attempt rejected."
                )

            key = (st.value, fid.value, eid, ds_id, seed_int)
            if not is_retry:
                if key in self.seen_primary_keys:
                    raise BudgetValidationError(
                        f"Duplicate primary execution key {key} requires explicit contingency retry flag."
                    )
                if self.scheduled_attempts + 1 > self.scheduled_cap:
                    raise BudgetExceededError(
                        f"Scheduled execution cap ({self.scheduled_cap}) reached; cannot schedule extra primary runs."
                    )
                self.seen_primary_keys.add(key)
                self.scheduled_attempts += 1
            else:
                if key not in self.seen_primary_keys:
                    raise BudgetValidationError(
                        f"Cannot authorize contingency retry for unattempted primary key {key}."
                    )
                if retry_reason is None:
                    raise BudgetValidationError("Contingency retry requires explicit FailureClass reason.")
                fc = FailureClass(retry_reason)
                if fc not in ALLOWED_CONTINGENCY_FAILURE_CLASSES:
                    raise BudgetValidationError(
                        f"FailureClass {fc.value!r} is NOT eligible for contingency retry; "
                        f"allowed={sorted(c.value for c in ALLOWED_CONTINGENCY_FAILURE_CLASSES)}"
                    )
                if self.contingency_attempts + 1 > self.contingency_reserve:
                    raise BudgetExceededError(
                        f"Contingency reserve ({self.contingency_reserve}) exhausted; retry rejected."
                    )
                self.contingency_attempts += 1

            entry = {
                "attempt_index": self.total_attempts,
                "stage": st.value,
                "fidelity": fid.value,
                "entrant_id": eid,
                "dataset_id": ds_id,
                "seed": seed_int,
                "is_retry": bool(is_retry),
                "retry_reason": FailureClass(retry_reason).value if retry_reason else None,
                "elapsed_wall_clock_s": round(elapsed_s, 3),
                "reserved_phase2_s": round(reserved_s, 3),
            }
            self.audit_log.append(entry)
            return OneDayAttemptAuthorization(
                attempt_index=self.total_attempts,
                stage=st.value,
                fidelity=fid.value,
                is_contingency=bool(is_retry),
                remaining_total=self.max_total_executions - self.total_attempts,
                remaining_contingency=self.contingency_reserve - self.contingency_attempts,
                remaining_wall_clock_s=round(rem_s, 3),
                reserved_phase2_s=round(reserved_s, 3),
            )

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_wall_clock_s": self.max_wall_clock_s,
            "elapsed_wall_clock_s": round(self.elapsed_wall_clock_s, 3),
            "recorded_wall_clock_s": round(self.recorded_wall_clock_s, 3),
            "remaining_wall_clock_s": round(self.remaining_wall_clock_s(), 3),
            "reserved_phase2_s": round(self.compute_reserved_phase2_s(), 3),
            "max_concurrent_main_entrants": self.max_concurrent_main_entrants,
            "total_attempts": self.total_attempts,
            "scheduled_attempts": self.scheduled_attempts,
            "contingency_attempts": self.contingency_attempts,
            "max_total_executions": self.max_total_executions,
            "deadline_reached": self.deadline_reached,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_file_crlf_variants(path: Path) -> tuple[str, str, str]:
    raw_h = hashlib.sha256()
    lf_h = hashlib.sha256()
    crlf_h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            raw_h.update(chunk)
            lf_chunk = chunk.replace(b"\r\n", b"\n")
            lf_h.update(lf_chunk)
            crlf_h.update(lf_chunk.replace(b"\n", b"\r\n"))
    return raw_h.hexdigest(), lf_h.hexdigest(), crlf_h.hexdigest()


def _sha256_file_canonical_lf(path: Path) -> str:
    """Hash a text artifact after canonicalizing CRLF to LF for cross-platform freezes."""
    canonical_bytes = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(canonical_bytes).hexdigest()


def _verify_sha256sums_manifest(repo_root: Path) -> tuple[bool, str, dict[str, Any]]:
    manifest_path = repo_root / "SHA256SUMS.txt"
    if not manifest_path.is_file():
        return False, "Missing SHA256SUMS.txt", {"checked": 0, "total": 0, "errors": ["Missing SHA256SUMS.txt"]}

    root_resolved = repo_root.resolve()
    expected: dict[str, str] = {}
    errors: list[str] = []
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            errors.append(f"line {line_no}: malformed entry")
            continue
        digest, rel = parts
        candidate = (repo_root / rel).resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError:
            errors.append(f"line {line_no}: path escapes repo root: {rel}")
            continue
        if rel in expected:
            errors.append(f"line {line_no}: duplicate entry: {rel}")
            continue
        expected[rel] = digest.lower()

    checked = 0
    for rel, exp_digest in expected.items():
        path = repo_root / rel
        if not path.is_file() or path.is_symlink():
            errors.append(f"MISSING/UNSAFE: {rel}")
            continue
        checked += 1
        actual, actual_lf, actual_crlf = _sha256_file_crlf_variants(path)
        if exp_digest not in (actual, actual_lf, actual_crlf):
            if path.suffix == ".ipynb":
                try:
                    nb = json.loads(path.read_text(encoding="utf-8"))
                    cells = []
                    for cell in nb.get("cells", []):
                        raw_src = cell.get("source", "")
                        src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
                        src = src.replace("\r\n", "\n").strip()
                        if "view-in-github" in str(cell.get("metadata", {})) or "colab-badge.svg" in src:
                            continue
                        cells.append({"cell_type": cell.get("cell_type"), "source": src})
                    nb_hash = hashlib.sha256(
                        json.dumps(cells, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest()
                    if nb_hash == exp_digest:
                        continue
                except Exception:
                    pass
            errors.append(f"MISMATCH: {rel}")

    if errors:
        return False, f"{len(errors)} manifest error(s) across {checked}/{len(expected)} entries", {
            "checked": checked,
            "total": len(expected),
            "error_count": len(errors),
            "errors": errors[:15],
        }
    return True, f"{checked}/{len(expected)} SHA-256 entries verified", {
        "checked": checked,
        "total": len(expected),
        "error_count": 0,
    }


def _check_git_tree_integrity(repo_root: Path) -> dict[str, Any]:
    """Require a clean checkout and a complete manifest identical to the committed inventory."""
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        if inside != "true":
            return {"status": "FAIL", "detail": "Repository path is not inside a Git worktree."}
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        if status.strip():
            return {"status": "FAIL", "detail": "Git worktree has tracked or untracked changes."}

        tracked_raw = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=repo_root,
            capture_output=True,
            timeout=10,
            check=True,
        ).stdout
        tracked = {p.decode("utf-8") for p in tracked_raw.split(b"\0") if p}
        manifest_path = repo_root / "SHA256SUMS.txt"
        manifest_entries = {
            line.split("  ", 1)[1]
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and "  " in line
        }
        expected = tracked - {"SHA256SUMS.txt"}
        if manifest_entries != expected:
            missing = sorted(expected - manifest_entries)
            extra = sorted(manifest_entries - expected)
            return {
                "status": "FAIL",
                "detail": f"Manifest inventory differs from tracked files (missing={missing[:8]}, extra={extra[:8]}).",
            }

        committed_manifest = subprocess.run(
            ["git", "show", "HEAD:SHA256SUMS.txt"],
            cwd=repo_root,
            capture_output=True,
            timeout=5,
            check=True,
        ).stdout
        working_manifest = manifest_path.read_bytes()
        if working_manifest.replace(b"\r\n", b"\n") != committed_manifest.replace(b"\r\n", b"\n"):
            return {"status": "FAIL", "detail": "Working SHA256SUMS.txt differs from the committed manifest."}
        return {
            "status": "PASS",
            "detail": f"Clean Git tree; committed manifest covers all {len(expected)} tracked files.",
        }
    except Exception as exc:
        return {"status": "FAIL", "detail": f"Git tree integrity check failed: {type(exc).__name__}: {exc}"}


def _probe_docker_daemon() -> dict[str, Any]:
    exe = shutil.which("docker")
    if not exe:
        return {"available": False, "detail": "docker CLI not found on PATH"}
    try:
        proc = subprocess.run(
            [exe, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return {"available": True, "detail": f"Docker daemon reachable (v{proc.stdout.strip()})"}
        msg = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
        return {"available": False, "detail": msg[:240]}
    except Exception as exc:
        return {"available": False, "detail": f"docker probe error: {exc}"}


def _check_dataset_staging_manifest(repo_root: Path) -> dict[str, Any]:
    candidates = [
        repo_root / "manifests" / "gc2" / "dataset_staging_manifest.json",
        repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json",
    ]
    manifest_path = next((p for p in candidates if p.is_file()), None)
    if manifest_path is None:
        return {
            "status": "FAIL",
            "detail": "Missing dataset_staging_manifest.json (checked manifests/gc2 and docs/championship/global-v2)",
        }

    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        datasets = list(doc.get("datasets") or [])
        total_ds = int(doc.get("total_datasets", 0))
        sa_cnt = int(doc.get("stage_a_count", 0))
        sb_cnt = int(doc.get("stage_b_count", 0))
        h_status = str(doc.get("holdout_status") or "")
        declared_disjoint = doc.get("disjointness_verified") is True
        all_hashed = len(datasets) == total_ds and all(
            len(str(d.get("content_sha256", ""))) == 64 for d in datasets
        )

        sa_rows = [d for d in datasets if d.get("stage") == CampaignStage.SCREENING.value]
        sb_rows = [d for d in datasets if d.get("stage") == CampaignStage.CONFIRMATORY.value]
        sa_ids = {str(d.get("dataset_id", "")).strip() for d in sa_rows if d.get("dataset_id")}
        sb_ids = {str(d.get("dataset_id", "")).strip() for d in sb_rows if d.get("dataset_id")}
        sa_ext = {str(d.get("external_id", "")).strip() for d in sa_rows if d.get("external_id")}
        sb_ext = {str(d.get("external_id", "")).strip() for d in sb_rows if d.get("external_id")}
        sa_did = {str(d.get("openml_data_id", "")).strip() for d in sa_rows if d.get("openml_data_id") is not None}
        sb_did = {str(d.get("openml_data_id", "")).strip() for d in sb_rows if d.get("openml_data_id") is not None}
        sa_fam = {str(d.get("dataset_family_key", "")).strip() for d in sa_rows if d.get("dataset_family_key")}
        sb_fam = {str(d.get("dataset_family_key", "")).strip() for d in sb_rows if d.get("dataset_family_key")}

        overlaps = {
            "dataset_id": sorted(sa_ids & sb_ids),
            "external_id": sorted(sa_ext & sb_ext),
            "openml_data_id": sorted(sa_did & sb_did),
            "dataset_family_key": sorted(sa_fam & sb_fam),
        }
        has_overlap = any(bool(v) for v in overlaps.values())
        counts_ok = (
            total_ds == 62
            and sa_cnt == 32
            and sb_cnt == 30
            and len(sa_rows) == 32
            and len(sb_rows) == 30
        )
        ok = counts_ok and all_hashed and declared_disjoint and not has_overlap and h_status == _HONEST_HOLDOUT_STATUS
        detail = (
            f"{manifest_path.relative_to(repo_root).as_posix()}: total={total_ds}, "
            f"stage_a={len(sa_rows)}, stage_b={len(sb_rows)}, disjoint={not has_overlap}"
        )
        if not ok:
            detail += f" (counts_ok={counts_ok}, hashed={all_hashed}, declared_disjoint={declared_disjoint}, overlaps={overlaps})"
        return {"status": "PASS" if ok else "FAIL", "detail": detail}
    except Exception as exc:
        return {"status": "FAIL", "detail": f"Invalid dataset_staging_manifest.json: {exc}"}


def _check_staged_dataset_contents(repo_root: Path, staging_dir: Path | str | None) -> dict[str, Any]:
    """Verify on-disk data+schema bytes against the signed-by-manifest content digests."""
    manifest_candidates = [
        repo_root / "manifests" / "gc2" / "dataset_staging_manifest.json",
        repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json",
    ]
    manifest_path = next((p for p in manifest_candidates if p.is_file()), None)
    root = Path(staging_dir) if staging_dir is not None else _default_staging_dir()
    if manifest_path is None or not root.is_dir():
        return {"status": "FAIL", "detail": f"Missing staging manifest or staged data directory: {root}"}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = list(manifest.get("datasets") or [])
        failures: list[str] = []
        checked = 0
        resolved_root = root.resolve()
        for row in rows:
            ds_id = str(row.get("dataset_id", ""))
            ds_dir = (root / ds_id).resolve()
            if not ds_id or not ds_dir.is_relative_to(resolved_root):
                failures.append(f"{ds_id or '<missing>'}:unsafe_dataset_path")
                continue
            schema_path = ds_dir / "data_schema.json"
            parquet_path = ds_dir / "data.parquet"
            csv_path = ds_dir / "data.csv.gz"
            if not schema_path.is_file():
                failures.append(f"{ds_id}:missing_schema")
                continue
            schema_bytes = schema_path.read_bytes()
            schema = json.loads(schema_bytes.decode("utf-8"))
            data_path = csv_path if schema.get("format") == "csv_gz" else parquet_path
            if not data_path.is_file():
                failures.append(f"{ds_id}:missing_data")
                continue
            hasher = hashlib.sha256()
            hasher.update(schema_bytes)
            hasher.update(data_path.read_bytes())
            checked += 1
            if hasher.hexdigest() != str(row.get("content_sha256", "")).strip().lower():
                failures.append(f"{ds_id}:content_sha256_mismatch")
        ok = checked == 62 and not failures
        return {
            "status": "PASS" if ok else "FAIL",
            "detail": f"verified_content_hashes={checked}/{len(rows)}, failures={failures[:12]}",
        }
    except Exception as exc:
        return {"status": "FAIL", "detail": f"Staged dataset content verification failed: {exc}"}


def _check_review_report_gate(
    repo_root: Path,
    *,
    head_sha: str | None,
    required: bool,
) -> dict[str, Any]:
    candidates = [
        repo_root / "docs" / "championship" / "one-day" / "INDEPENDENT_REVIEW_REPORT.md",
        repo_root / "INDEPENDENT_REVIEW_REPORT.md",
        repo_root / "docs" / "championship" / "global-v2" / "INDEPENDENT_REVIEW_REPORT.md",
    ]
    rev_path = next((p for p in candidates if p.is_file()), None)
    if rev_path is not None and head_sha:
        rev_text = rev_path.read_text(encoding="utf-8")
        sections = re.split(r"(?m)^##\s+", rev_text)
        sha_sections = [s for s in sections if head_sha in s]
        pass_found = any(
            re.search(
                r"(?im)^\s*(?:#{1,4}\s*)?(?:\*{1,2})?(?:(?:pass[-\s]\d+|independent|final)\s+)*verdict\b[\s*:`]*PASS[\s*`]*$",
                sec,
            )
            and not re.search(
                r"(?im)^\s*(?:#{1,4}\s*)?(?:\*{1,2})?(?:(?:pass[-\s]\d+|independent|final)\s+)*verdict\b[\s*:`]*(?:FAIL|CONDITIONAL[\s_-]+PASS)\b",
                sec,
            )
            for sec in sha_sections
        )
        if pass_found:
            return {
                "status": "PASS",
                "detail": f"Verified PASS verdict in {rev_path.name} for {head_sha[:12]}",
            }
        return {
            "status": "NOT_RUN" if required else "ADVISORY",
            "detail": f"{rev_path.name} not bound with PASS verdict to current HEAD {head_sha[:12]}",
        }
    return {
        "status": "NOT_RUN" if required else "ADVISORY",
        "detail": "INDEPENDENT_REVIEW_REPORT.md missing or git HEAD SHA unavailable",
    }


def evaluate_one_day_preflight(
    repo_root: Path | str,
    *,
    mode: ExecutionMode | DataOfficiality | str = ExecutionMode.OFFICIAL_SANDBOXED.value,
    staging_dir: Path | str | None = None,
    require_review_report: bool | None = None,
) -> dict[str, Any]:
    """Run dedicated fail-closed preflight checks for AMDE GC2 One-Day Championship (2.1.0-one-day)."""
    root = Path(repo_root)
    mode_val = ExecutionMode(mode.value if isinstance(mode, Enum) else str(mode)).value
    is_official = mode_val == ExecutionMode.OFFICIAL_SANDBOXED.value
    req_review = is_official if require_review_report is None else bool(require_review_report)

    one_day_docs = root / "docs" / "championship" / "one-day"
    gates: dict[str, dict[str, Any]] = {}

    # 1. protocol_one_day_2_1_0.json
    proto_path = one_day_docs / "protocol_one_day_2_1_0.json"
    if proto_path.is_file():
        try:
            proto_raw = json.loads(proto_path.read_text(encoding="utf-8"))
            errs = validate_one_day_protocol_spec(proto_raw)
            gates["protocol_one_day_valid"] = {
                "status": "PASS" if not errs else "FAIL",
                "detail": f"protocol {GC2_ONE_DAY_PROTOCOL_VERSION} valid" if not errs else "; ".join(errs),
            }
        except Exception as exc:
            gates["protocol_one_day_valid"] = {"status": "FAIL", "detail": f"Protocol load failed: {exc}"}
    else:
        gates["protocol_one_day_valid"] = {"status": "FAIL", "detail": "Missing docs/championship/one-day/protocol_one_day_2_1_0.json"}

    # 2. campaign_one_day.yaml
    camp_path = one_day_docs / "campaign_one_day.yaml"
    if camp_path.is_file():
        try:
            camp_raw = load_one_day_spec_file(camp_path)
            camp_summary = validate_one_day_campaign_spec(camp_raw)
            gates["campaign_one_day_valid"] = {
                "status": "PASS",
                "detail": (
                    f"n_entrants={camp_summary['n_entrants']}, "
                    f"stage_a={camp_summary['stage_a_datasets']}, "
                    f"stage_b={camp_summary['stage_b_datasets']}, "
                    f"wall_cap_s={camp_summary['wall_clock_budget_s']}"
                ),
            }
        except Exception as exc:
            gates["campaign_one_day_valid"] = {"status": "FAIL", "detail": str(exc)}
    else:
        gates["campaign_one_day_valid"] = {"status": "FAIL", "detail": "Missing docs/championship/one-day/campaign_one_day.yaml"}

    # Official entrants must be the exact frozen registry cohort used by the campaign.
    registry_path = root / "docs" / "championship" / "global-v2" / "competitor_registry_draft.json"
    registry_schema_path = root / "docs" / "championship" / "global-v2" / "competitor_registry.schema.json"
    if registry_path.is_file() and registry_schema_path.is_file() and camp_path.is_file():
        try:
            from .registry import validate_competitor_registry

            registry_doc = json.loads(registry_path.read_text(encoding="utf-8"))
            registry_schema = json.loads(registry_schema_path.read_text(encoding="utf-8"))
            registry_summary = validate_competitor_registry(registry_doc, registry_schema)
            campaign_ids = list((camp_raw or {}).get("entrants_main_track") or [])
            registry_ids = list(registry_summary.get("eligible_main_track_ids") or [])
            registry_ok = bool(registry_summary.get("valid")) and len(registry_ids) == 10 and set(registry_ids) == set(campaign_ids)
            gates["competitor_registry_valid"] = {
                "status": "PASS" if registry_ok else "FAIL",
                "detail": f"eligible_main_track={len(registry_ids)}, campaign_match={set(registry_ids) == set(campaign_ids)}",
            }
        except Exception as exc:
            gates["competitor_registry_valid"] = {"status": "FAIL", "detail": f"Registry validation failed: {exc}"}
    else:
        gates["competitor_registry_valid"] = {"status": "FAIL", "detail": "Missing competitor registry or schema."}

    # Statistical claims are release-gated by a frozen SAP tied to canonical LF text hashes.
    sap_path = one_day_docs / "statistical_analysis_plan.json"
    if sap_path.is_file() and proto_path.is_file() and camp_path.is_file():
        try:
            sap_doc = json.loads(sap_path.read_text(encoding="utf-8"))
            frozen_spec = sap_doc.get("frozen_specification") or {}
            frozen_hashes_match = (
                str(frozen_spec.get("frozen_protocol_sha256", "")).lower() == _sha256_file_canonical_lf(proto_path)
                and str(frozen_spec.get("frozen_campaign_sha256", "")).lower() == _sha256_file_canonical_lf(camp_path)
            )
            assumptions_justified = (
                sap_doc.get("readiness_status") == "JUSTIFIED"
                and sap_doc.get("selection_error_guarantee_justified") is True
                and math.isclose(float(sap_doc.get("target_fwer", -1.0)), 0.01, rel_tol=0.0, abs_tol=1e-12)
                and bool(sap_doc.get("independent_reviewer_signoff"))
                and frozen_hashes_match
            )
            gates["statistical_analysis_plan"] = {
                "status": "PASS" if assumptions_justified else ("BLOCKED" if is_official else "ADVISORY"),
                "detail": (
                    "SAP assumptions, reviewer signoff, FWER target, and frozen hashes verified."
                    if assumptions_justified
                    else f"SAP does not justify the 1% selection-error claim (status={sap_doc.get('readiness_status')}, "
                    f"guarantee_justified={sap_doc.get('selection_error_guarantee_justified')}, hashes_match={frozen_hashes_match})."
                ),
            }
        except Exception as exc:
            gates["statistical_analysis_plan"] = {"status": "BLOCKED" if is_official else "ADVISORY", "detail": f"SAP validation failed: {exc}"}
    else:
        gates["statistical_analysis_plan"] = {
            "status": "BLOCKED" if is_official else "ADVISORY",
            "detail": "Missing frozen statistical_analysis_plan.json; official selection-error certification is blocked.",
        }

    # 3. dataset_staging_manifest.json (disjointness + counts + hashes)
    gates["dataset_staging_manifest_valid"] = _check_dataset_staging_manifest(root)
    staged_content_gate = _check_staged_dataset_contents(root, staging_dir)
    if staged_content_gate["status"] != "PASS" and not is_official:
        staged_content_gate["status"] = "ADVISORY"
    gates["staged_dataset_content_hashes"] = staged_content_gate

    # The One-Day campaign must point to the same dataset bytes and identities as the GC2 staging manifest.
    manifest_candidates = [
        root / "manifests" / "gc2" / "dataset_staging_manifest.json",
        root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json",
    ]
    manifest_path = next((p for p in manifest_candidates if p.is_file()), None)
    if manifest_path is not None and camp_path.is_file():
        try:
            manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_rows = {str(d.get("dataset_id")): d for d in (manifest_doc.get("datasets") or [])}
            camp_rows = camp_raw.get("stages") or {}
            alignment_errors: list[str] = []
            for stage_key in ("stage_a_screening", "stage_b_confirmatory"):
                stage = "stage_a_screening" if stage_key == "stage_a_screening" else "stage_b_confirmatory"
                for row in (camp_rows.get(stage_key) or {}).get("datasets") or []:
                    ds_id = str(row.get("dataset_id", ""))
                    manifest_row = manifest_rows.get(ds_id)
                    if manifest_row is None or manifest_row.get("stage") != stage:
                        alignment_errors.append(f"{stage_key}:{ds_id}:missing_or_wrong_stage")
                        continue
                    for key in (
                        "external_id",
                        "openml_data_id",
                        "dataset_family_key",
                        "content_sha256",
                        "task_type",
                        "category",
                        "primary_metric",
                        "budget_tier",
                    ):
                        if str(row.get(key)) != str(manifest_row.get(key)):
                            alignment_errors.append(f"{stage_key}:{ds_id}:{key}")
            gates["campaign_dataset_manifest_alignment"] = {
                "status": "PASS" if not alignment_errors else "FAIL",
                "detail": f"aligned_rows={len(camp_rows.get('stage_a_screening', {}).get('datasets', [])) + len(camp_rows.get('stage_b_confirmatory', {}).get('datasets', []))}, mismatches={alignment_errors[:12]}",
            }
        except Exception as exc:
            gates["campaign_dataset_manifest_alignment"] = {"status": "FAIL", "detail": f"Dataset alignment check failed: {exc}"}
    else:
        gates["campaign_dataset_manifest_alignment"] = {"status": "FAIL", "detail": "Missing campaign or dataset staging manifest."}

    # 4. docker/gc2/image_manifest.json (11/11 Dockerfile SHA-256 + image digests for OFFICIAL_SANDBOXED)
    img_manifest_path = root / "docker" / "gc2" / "image_manifest.json"
    if img_manifest_path.is_file():
        try:
            img_doc = json.loads(img_manifest_path.read_text(encoding="utf-8"))
            images = list(img_doc.get("images") or [])
            qual_status = str(img_doc.get("qualification_status", "UNKNOWN"))
            manifest_daemon_ok = bool(img_doc.get("docker_daemon_available"))

            hash_mismatches: list[str] = []
            missing_digests: list[str] = []
            for item in images:
                eid = str(item.get("entrant_id", "unknown"))
                df_rel = str(item.get("dockerfile", ""))
                df_path = root / df_rel
                if not df_rel or not df_path.is_file():
                    hash_mismatches.append(f"{eid}:missing_dockerfile")
                else:
                    actual_df_hash = _sha256_file(df_path)
                    if actual_df_hash != str(item.get("dockerfile_sha256", "")):
                        hash_mismatches.append(f"{eid}:dockerfile_sha256_mismatch")
                digest = str(item.get("image_digest") or "").strip()
                if not bool(item.get("container_smoke_passed")) or not digest.startswith("sha256:"):
                    missing_digests.append(eid)

            if len(images) != 11 or hash_mismatches:
                gates["docker_images_verified"] = {
                    "status": "FAIL",
                    "detail": f"images={len(images)}/11, hash_issues={hash_mismatches}",
                }
            elif is_official and (not manifest_daemon_ok or missing_digests or not qual_status.startswith("QUALIFIED_")):
                status_val = "BLOCKED" if (not manifest_daemon_ok or "BLOCKED" in qual_status) else "FAIL"
                gates["docker_images_verified"] = {
                    "status": status_val,
                    "detail": f"qual_status={qual_status}, missing_digests={missing_digests}",
                }
            else:
                gates["docker_images_verified"] = {
                    "status": "PASS",
                    "detail": f"11/11 Dockerfile SHA-256 verified (official_digests_ready={len(missing_digests) == 0})",
                }
        except Exception as exc:
            gates["docker_images_verified"] = {"status": "FAIL", "detail": f"Invalid image_manifest.json: {exc}"}
    else:
        gates["docker_images_verified"] = {"status": "FAIL", "detail": "Missing docker/gc2/image_manifest.json"}

    # 5. Live Docker daemon availability (fail-closed for OFFICIAL_SANDBOXED)
    docker_probe = _probe_docker_daemon()
    if docker_probe["available"]:
        gates["docker_daemon_available"] = {"status": "PASS", "detail": docker_probe["detail"]}
    elif is_official:
        gates["docker_daemon_available"] = {"status": "BLOCKED", "detail": docker_probe["detail"]}
    else:
        gates["docker_daemon_available"] = {"status": "ADVISORY", "detail": docker_probe["detail"]}

    # 6. SHA256SUMS.txt verification and exact clean source-tree identity
    sha_ok, sha_detail, _ = _verify_sha256sums_manifest(root)
    if sha_ok:
        gates["sha256_manifest_verified"] = {"status": "PASS", "detail": sha_detail}
    else:
        gates["sha256_manifest_verified"] = {
            "status": "FAIL" if is_official else "ADVISORY",
            "detail": sha_detail,
        }
    gates["git_tree_integrity"] = _check_git_tree_integrity(root)

    # 7. INDEPENDENT_REVIEW_REPORT.md bound to exact HEAD SHA
    head_sha = _current_head_sha(root)
    gates["independent_review_report"] = _check_review_report_gate(
        root,
        head_sha=head_sha,
        required=req_review,
    )

    if is_official:
        blockers = [k for k, v in gates.items() if v["status"] != "PASS"]
        advisories: list[str] = []
    else:
        demo_required = [
            "protocol_one_day_valid",
            "campaign_one_day_valid",
            "dataset_staging_manifest_valid",
            "campaign_dataset_manifest_alignment",
            "competitor_registry_valid",
        ]
        if req_review:
            demo_required.append("independent_review_report")
        blockers = [k for k in demo_required if gates[k]["status"] != "PASS"]
        advisories = [k for k, v in gates.items() if k not in demo_required and v["status"] != "PASS"]

    ready_official = all(v["status"] == "PASS" for v in gates.values())
    ready_demo = all(
        gates[k]["status"] == "PASS"
        for k in ("protocol_one_day_valid", "campaign_one_day_valid", "dataset_staging_manifest_valid")
    ) and (not req_review or gates["independent_review_report"]["status"] == "PASS")

    return {
        "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
        "mode": mode_val,
        "head_sha": head_sha,
        "staging_dir_configured": str(scrub_secrets(str(staging_dir or _default_staging_dir()))),
        "ready_for_official_campaign": ready_official,
        "ready_for_demo": ready_demo,
        "blockers": blockers,
        "advisories": advisories,
        "gates": gates,
    }


def _apply_stage_c_perturbation(
    *,
    condition_id: str,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    X_test: Any,
    task_type: str,
    seed: int,
) -> tuple[Any, Any, Any, Any, Any]:
    """Apply deterministic Stage C robustness perturbation for a given condition_id."""
    rng = np.random.default_rng(int(seed) + sum(ord(ch) for ch in condition_id))
    y_tr = np.asarray(y_train).copy()
    y_va = np.asarray(y_val).copy()

    is_df = hasattr(X_train, "columns") and hasattr(X_train, "iloc")
    if is_df:
        import pandas as pd

        X_tr = X_train.copy().reset_index(drop=True)
        X_va = X_val.copy().reset_index(drop=True)
        X_te = X_test.copy().reset_index(drop=True)
        num_cols = [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c].dtype) and not pd.api.types.is_bool_dtype(X_tr[c].dtype)]

        if condition_id == "missing_values_mcar_mar_30pct":
            for col in X_tr.columns:
                m_tr = rng.random(len(X_tr)) < 0.30
                m_te = rng.random(len(X_te)) < 0.30
                if pd.api.types.is_integer_dtype(X_tr[col].dtype):
                    X_tr[col] = X_tr[col].astype("float64")
                    X_te[col] = X_te[col].astype("float64")
                X_tr.loc[m_tr, col] = np.nan if col in num_cols else None
                X_te.loc[m_te, col] = np.nan if col in num_cols else None
        elif condition_id == "label_noise_10pct_train_only":
            n_flip = max(1, int(0.10 * len(y_tr)))
            idx_flip = rng.choice(len(y_tr), size=n_flip, replace=False)
            if task_type == "regression":
                std_y = float(np.std(y_tr)) or 1.0
                y_tr[idx_flip] = y_tr[idx_flip] + rng.normal(0.0, 1.5 * std_y, size=n_flip)
            else:
                classes = np.unique(y_tr)
                if len(classes) >= 2:
                    for pos in idx_flip:
                        others = [c for c in classes if c != y_tr[pos]]
                        y_tr[pos] = rng.choice(others)
        elif condition_id == "outliers_5pct_8iqr_train_only" and num_cols:
            n_out = max(1, int(0.05 * len(X_tr)))
            rows = rng.choice(len(X_tr), size=n_out, replace=False)
            cols = rng.choice(len(num_cols), size=n_out)
            for c in num_cols:
                X_tr[c] = X_tr[c].astype("float64")
            for r_i, c_idx in zip(rows, cols):
                cname = num_cols[int(c_idx)]
                col_vals = pd.to_numeric(X_tr[cname], errors="coerce").to_numpy(dtype=np.float64)
                finite = col_vals[np.isfinite(col_vals)]
                if finite.size >= 2:
                    q75, q25 = np.percentile(finite, [75, 25])
                    iqr = max(1.0, float(q75 - q25))
                else:
                    iqr = 1.0
                cur = float(X_tr.at[int(r_i), cname]) if pd.notna(X_tr.at[int(r_i), cname]) else 0.0
                X_tr.at[int(r_i), cname] = cur + 8.0 * iqr * (1.0 if rng.random() > 0.5 else -1.0)
        elif condition_id == "high_dimensional_plus500_noise":
            n_noise = 128 if len(X_tr) < 200 else 500
            noise_cols = [f"__gc2_noise_{i}" for i in range(n_noise)]
            X_tr = pd.concat([X_tr, pd.DataFrame(rng.normal(0.0, 1.0, size=(len(X_tr), n_noise)), columns=noise_cols)], axis=1)
            X_va = pd.concat([X_va, pd.DataFrame(rng.normal(0.0, 1.0, size=(len(X_va), n_noise)), columns=noise_cols)], axis=1)
            X_te = pd.concat([X_te, pd.DataFrame(rng.normal(0.0, 1.0, size=(len(X_te), n_noise)), columns=noise_cols)], axis=1)
        elif condition_id == "near_duplicate_15pct_jitter":
            n_dup = max(1, int(0.15 * len(X_tr)))
            dup_idx = rng.choice(len(X_tr), size=n_dup, replace=True)
            dup_df = X_tr.iloc[dup_idx].copy().reset_index(drop=True)
            for c in num_cols:
                dup_df[c] = dup_df[c].astype("float64") + rng.normal(0.0, 1e-3, size=n_dup)
                X_tr[c] = X_tr[c].astype("float64")
            X_tr = pd.concat([X_tr, dup_df], axis=0, ignore_index=True)
            y_tr = np.concatenate([y_tr, y_tr[dup_idx]])
        elif condition_id == "distribution_shift_covariate" and num_cols:
            for cname in num_cols[:3]:
                tr_vals = pd.to_numeric(X_tr[cname], errors="coerce").to_numpy(dtype=np.float64)
                std_c = float(np.nanstd(tr_vals)) if np.any(np.isfinite(tr_vals)) else 1.0
                std_c = std_c if math.isfinite(std_c) and std_c > 0 else 1.0
                X_te[cname] = pd.to_numeric(X_te[cname], errors="coerce").astype("float64") + 0.75 * std_c
        elif condition_id == "high_cardinality_1000_levels":
            hc_cols = [f"__gc2_hc_{i}" for i in range(3)]
            X_tr = pd.concat([X_tr, pd.DataFrame(rng.integers(0, 1000, size=(len(X_tr), 3)).astype(np.float64), columns=hc_cols)], axis=1)
            X_va = pd.concat([X_va, pd.DataFrame(rng.integers(0, 1000, size=(len(X_va), 3)).astype(np.float64), columns=hc_cols)], axis=1)
            X_te = pd.concat([X_te, pd.DataFrame(rng.integers(0, 1000, size=(len(X_te), 3)).astype(np.float64), columns=hc_cols)], axis=1)
        elif condition_id == "class_imbalance_10_to_1" and task_type != "regression":
            classes, counts = np.unique(y_tr, return_counts=True)
            if len(classes) == 2 and min(counts) >= 4:
                min_cls = classes[int(np.argmin(counts))]
                maj_cls = classes[int(np.argmax(counts))]
                maj_idx = np.flatnonzero(y_tr == maj_cls)
                min_idx = np.flatnonzero(y_tr == min_cls)
                keep_min = min_idx[: max(2, min(len(min_idx), max(2, len(maj_idx) // 10)))]
                keep = np.sort(np.concatenate([maj_idx, keep_min]))
                X_tr = X_tr.iloc[keep].reset_index(drop=True)
                y_tr = y_tr[keep]

        return X_tr, y_tr, X_va, y_va, X_te

    X_tr = np.asarray(X_train, dtype=np.float64).copy()
    X_va = np.asarray(X_val, dtype=np.float64).copy()
    X_te = np.asarray(X_test, dtype=np.float64).copy()

    if condition_id == "missing_values_mcar_mar_30pct":
        mask_tr = rng.random(X_tr.shape) < 0.30
        mask_te = rng.random(X_te.shape) < 0.30
        X_tr[mask_tr] = np.nan
        X_te[mask_te] = np.nan
    elif condition_id == "label_noise_10pct_train_only":
        n_flip = max(1, int(0.10 * len(y_tr)))
        idx_flip = rng.choice(len(y_tr), size=n_flip, replace=False)
        if task_type == "regression":
            std_y = float(np.std(y_tr)) or 1.0
            y_tr[idx_flip] = y_tr[idx_flip] + rng.normal(0.0, 1.5 * std_y, size=n_flip)
        else:
            classes = np.unique(y_tr)
            if len(classes) >= 2:
                for pos in idx_flip:
                    others = [c for c in classes if c != y_tr[pos]]
                    y_tr[pos] = rng.choice(others)
    elif condition_id == "outliers_5pct_8iqr_train_only":
        n_out = max(1, int(0.05 * X_tr.shape[0]))
        rows = rng.choice(X_tr.shape[0], size=n_out, replace=False)
        cols = rng.integers(0, max(1, X_tr.shape[1]), size=n_out)
        for r_i, c_i in zip(rows, cols):
            col_vals = X_tr[:, c_i]
            q75, q25 = np.nanpercentile(col_vals, [75, 25])
            iqr = max(1.0, float(q75 - q25))
            X_tr[r_i, c_i] += 8.0 * iqr * (1.0 if rng.random() > 0.5 else -1.0)
    elif condition_id == "high_dimensional_plus500_noise":
        n_noise = 128 if X_tr.shape[0] < 200 else 500
        X_tr = np.hstack([X_tr, rng.normal(0.0, 1.0, size=(X_tr.shape[0], n_noise))])
        X_va = np.hstack([X_va, rng.normal(0.0, 1.0, size=(X_va.shape[0], n_noise))])
        X_te = np.hstack([X_te, rng.normal(0.0, 1.0, size=(X_te.shape[0], n_noise))])
    elif condition_id == "near_duplicate_15pct_jitter":
        n_dup = max(1, int(0.15 * X_tr.shape[0]))
        dup_idx = rng.choice(X_tr.shape[0], size=n_dup, replace=True)
        jitter = rng.normal(0.0, 1e-3, size=(n_dup, X_tr.shape[1]))
        X_tr = np.vstack([X_tr, X_tr[dup_idx] + jitter])
        y_tr = np.concatenate([y_tr, y_tr[dup_idx]])
    elif condition_id == "distribution_shift_covariate":
        n_shift = min(3, X_te.shape[1])
        for c_i in range(n_shift):
            std_c = float(np.nanstd(X_tr[:, c_i])) or 1.0
            X_te[:, c_i] = X_te[:, c_i] + 0.75 * std_c
    elif condition_id == "high_cardinality_1000_levels":
        n_levels = 1000.0
        X_tr = np.hstack([X_tr, rng.integers(0, int(n_levels), size=(X_tr.shape[0], 3)).astype(np.float64)])
        X_va = np.hstack([X_va, rng.integers(0, int(n_levels), size=(X_va.shape[0], 3)).astype(np.float64)])
        X_te = np.hstack([X_te, rng.integers(0, int(n_levels), size=(X_te.shape[0], 3)).astype(np.float64)])
    elif condition_id == "class_imbalance_10_to_1" and task_type != "regression":
        classes, counts = np.unique(y_tr, return_counts=True)
        if len(classes) == 2 and min(counts) >= 4:
            min_cls = classes[int(np.argmin(counts))]
            maj_cls = classes[int(np.argmax(counts))]
            maj_idx = np.flatnonzero(y_tr == maj_cls)
            min_idx = np.flatnonzero(y_tr == min_cls)
            keep_min = min_idx[: max(2, min(len(min_idx), max(2, len(maj_idx) // 10)))]
            keep = np.sort(np.concatenate([maj_idx, keep_min]))
            X_tr = X_tr[keep]
            y_tr = y_tr[keep]

    return X_tr, y_tr, X_va, y_va, X_te


class OneDayCampaignRunner:
    """Orchestrates the AMDE GC2 One-Day Championship (2.1.0-one-day)."""

    def __init__(
        self,
        *,
        repo_root: Path | str,
        store: ObservatoryStore,
        evidence_root: Path | str | None = None,
        campaign_id: str = "amde-gc2-one-day-001",
        mode: ExecutionMode | DataOfficiality | str = ExecutionMode.DEMO_NON_OFFICIAL,
        officiality: DataOfficiality | str | None = None,
        staging_dir: Path | str | None = None,
        max_wall_clock_s: float = ONE_DAY_MAX_WALL_CLOCK_S,
        max_concurrent_main_entrants: int = ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS,
        alpha_elim_skill: float = ONE_DAY_ALPHA_ELIM_SKILL,
        alpha_elim_reliability: float = ONE_DAY_ALPHA_ELIM_RELIABILITY,
        alpha_conf: float = ONE_DAY_ALPHA_CONF,
        min_datasets_before_elim: int = ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM,
        min_confirmation_datasets: int = ONE_DAY_MIN_CONFIRMATION_DATASETS,
        rope_delta: float = ONE_DAY_ROPE_DELTA,
        min_completion_rate: float = ONE_DAY_MIN_COMPLETION_RATE,
        min_paired_coverage: float = ONE_DAY_MIN_PAIRED_COVERAGE,
        est_confirm_step_s: float | None = None,
        stage_cd_reserve_s: float | None = None,
        require_review_report: bool | None = None,
        custom_executor: Callable[..., AutoMLFitResult] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.store = store
        self.campaign_id = str(campaign_id)
        eff_mode = officiality if officiality is not None else mode
        self.mode = ExecutionMode(eff_mode.value if isinstance(eff_mode, Enum) else str(eff_mode))
        self.officiality = self.mode.value
        self.staging_dir = Path(staging_dir) if staging_dir is not None else _default_staging_dir()
        self.evidence_root = Path(evidence_root) if evidence_root is not None else (self.staging_dir / "evidence")
        self.require_review_report = require_review_report

        if self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
            if int(max_concurrent_main_entrants) != ONE_DAY_MAX_CONCURRENT_MAIN_ENTRANTS:
                raise RuntimeError("OFFICIAL_SANDBOXED requires exactly one active Main Track entrant.")
            if not (0.0 < float(max_wall_clock_s) <= ONE_DAY_MAX_WALL_CLOCK_S):
                raise RuntimeError("OFFICIAL_SANDBOXED max_wall_clock_s must be in (0, 86400].")

        if custom_executor is not None and self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
            raise RuntimeError("custom_executor is forbidden in OFFICIAL_SANDBOXED mode.")
        self.custom_executor = custom_executor

        self.alpha_elim_skill = float(alpha_elim_skill)
        self.alpha_elim_reliability = float(alpha_elim_reliability)
        self.alpha_conf = float(alpha_conf)
        self.min_datasets_before_elim = int(min_datasets_before_elim)
        self.min_confirmation_datasets = int(min_confirmation_datasets)
        self.rope_delta = float(rope_delta)
        self.min_completion_rate = float(min_completion_rate)
        self.min_paired_coverage = float(min_paired_coverage)

        if self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
            frozen_rules = (
                (self.alpha_elim_skill, ONE_DAY_ALPHA_ELIM_SKILL),
                (self.alpha_elim_reliability, ONE_DAY_ALPHA_ELIM_RELIABILITY),
                (self.alpha_conf, ONE_DAY_ALPHA_CONF),
                (self.min_datasets_before_elim, ONE_DAY_MIN_EXPLORATION_DATASETS_BEFORE_ELIM),
                (self.rope_delta, ONE_DAY_ROPE_DELTA),
                (self.min_completion_rate, ONE_DAY_MIN_COMPLETION_RATE),
                (self.min_paired_coverage, ONE_DAY_MIN_PAIRED_COVERAGE),
            )
            if any(not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12) for actual, expected in frozen_rules):
                raise RuntimeError("OFFICIAL_SANDBOXED cannot override frozen One-Day statistical thresholds.")
            if self.min_confirmation_datasets < ONE_DAY_MIN_CONFIRMATION_DATASETS:
                raise RuntimeError(
                    f"OFFICIAL_SANDBOXED requires at least {ONE_DAY_MIN_CONFIRMATION_DATASETS} confirmation datasets."
                )

        flush_buf = min(30.0, 0.01 * float(max_wall_clock_s)) if float(max_wall_clock_s) >= 300.0 else 0.0
        self.enforcer = OneDayBudgetEnforcer(
            max_wall_clock_s=max_wall_clock_s,
            max_concurrent_main_entrants=max_concurrent_main_entrants,
            est_confirm_step_s=est_confirm_step_s,
            stage_cd_reserve_s=stage_cd_reserve_s,
            min_confirm_datasets=min_confirmation_datasets,
            deadline_flush_buffer_s=flush_buf,
        )
        self.scheduler = ContextualDatasetScheduler(campaign_id=self.campaign_id)
        self.racer = MultiFidelityRacer(campaign_id=self.campaign_id)
        self._gc2_runner: Any | None = None
        self._policy_frozen: bool = False
        self._frozen_policy_snapshot: dict[str, Any] | None = None
        self._official_preflight_passed: bool = False

    def _get_gc2_runner(self) -> Any:
        if self._gc2_runner is None:
            from .runner import GC2CampaignRunner  # lazy import avoids top-level yaml dependency

            self._gc2_runner = GC2CampaignRunner(
                repo_root=self.repo_root,
                store=self.store,
                evidence_root=self.evidence_root,
                campaign_id=self.campaign_id,
                officiality=self.officiality,
                staging_dir=self.staging_dir,
            )
        return self._gc2_runner

    def register_campaign(self, *, status: str = "ACTIVE", spec: Mapping[str, Any] | None = None) -> None:
        base_spec = {
            "officiality": self.officiality,
            "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
            "max_wall_clock_s": self.enforcer.max_wall_clock_s,
            "max_concurrent_main_entrants": self.enforcer.max_concurrent_main_entrants,
        }
        if spec:
            base_spec.update(dict(spec))
        register = (
            self.store.create_campaign_once
            if self.mode == ExecutionMode.OFFICIAL_SANDBOXED
            else self.store.upsert_campaign
        )
        register(
            campaign_id=self.campaign_id,
            protocol_version=GC2_ONE_DAY_PROTOCOL_VERSION,
            officiality=self.officiality,
            status=status,
            max_budget=self.enforcer.max_total_executions,
            scheduled_budget=self.enforcer.scheduled_cap,
            contingency_reserve=self.enforcer.contingency_reserve,
            spec=base_spec,
            created_utc=_utc_now(),
        )

    def _assert_mode_authorized(self) -> None:
        if self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
            if self._official_preflight_passed:
                return
            pf = evaluate_one_day_preflight(
                self.repo_root,
                mode=ExecutionMode.OFFICIAL_SANDBOXED.value,
                staging_dir=self.staging_dir,
                require_review_report=self.require_review_report,
            )
            if not pf["ready_for_official_campaign"]:
                raise RuntimeError(f"OFFICIAL_SANDBOXED blocked by One-Day preflight gates: {pf['blockers']}")
            self._official_preflight_passed = True

    def _load_staged_splits(
        self,
        dataset_meta: Mapping[str, Any],
        seed: int,
        manifest_index: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        from .datasets import build_split_indices, load_dataframe_preserving_dtypes

        ds_id = str(dataset_meta["dataset_id"])
        ds_dir = self.staging_dir / ds_id
        stage_root = self.staging_dir.resolve()
        resolved_ds_dir = ds_dir.resolve()
        if not resolved_ds_dir.is_relative_to(stage_root):
            raise ValueError(f"Dataset path escapes configured staging directory: {ds_id!r}")
        parquet_path = ds_dir / "data.parquet"
        csv_path = ds_dir / "data.csv.gz"
        schema_path = ds_dir / "data_schema.json"
        data_file = parquet_path if parquet_path.is_file() else csv_path
        if not data_file.is_file() or not schema_path.is_file():
            raise FileNotFoundError(
                f"Staged dataset {ds_id!r} not found under {ds_dir}; pass dataset_loader for synthetic tasks."
            )

        m_entry = dict((manifest_index or {}).get(ds_id) or {})
        expected_content_hash = str(dataset_meta.get("content_sha256") or m_entry.get("content_sha256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected_content_hash):
            raise ValueError(f"Staged dataset {ds_id!r} has no valid manifest content hash.")
        content_hasher = hashlib.sha256()
        content_hasher.update(schema_path.read_bytes())
        content_hasher.update(data_file.read_bytes())
        actual_content_hash = content_hasher.hexdigest()
        if actual_content_hash != expected_content_hash:
            raise ValueError(
                f"Staged dataset {ds_id!r} content hash mismatch: expected {expected_content_hash}, "
                f"got {actual_content_hash}."
            )

        df = load_dataframe_preserving_dtypes(data_file, schema_path)
        target_col = str(dataset_meta.get("target_column") or m_entry.get("target_column") or df.columns[-1])
        task_type = str(dataset_meta.get("task_type") or m_entry.get("task_type") or "binary")
        category = str(dataset_meta.get("category") or m_entry.get("category") or "iid_classification")
        split_cfg = dataset_meta.get("split_meta") or m_entry.get("split_meta") or {}

        splits = build_split_indices(
            df,
            target_col=target_col,
            task_type=task_type,
            category=category,
            seed=int(seed),
            split_config=split_cfg,
        )
        feat_cols = [c for c in df.columns if c != target_col]
        X_all = df[feat_cols]
        y_all = df[target_col].to_numpy()
        return {
            "X_train": X_all.iloc[splits["train_idx"]].reset_index(drop=True),
            "y_train": y_all[splits["train_idx"]],
            "X_val": X_all.iloc[splits["val_idx"]].reset_index(drop=True),
            "y_val": y_all[splits["val_idx"]],
            "X_test": X_all.iloc[splits["test_idx"]].reset_index(drop=True),
            "y_test": y_all[splits["test_idx"]],
            "split_kind": str(splits["split_meta"].get("policy", category)),
        }

    def execute_attempt(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Execute one demo attempt; official attempts are only callable by the campaign orchestrator."""
        if self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
            raise RuntimeError("Direct execute_attempt is unavailable in OFFICIAL_SANDBOXED mode.")
        return self._execute_attempt(*args, **kwargs)

    def _execute_attempt(
        self,
        *,
        stage: CampaignStage | str,
        fidelity: FidelityLevel | str = FidelityLevel.HIGH,
        entrant_id: str,
        dataset_id: str,
        task_type: str,
        seed: int,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
        y_test: Any,
        primary_metric: str,
        category: str = "iid_classification",
        split_kind: str = "iid",
        budget_tier: str = "medium",
        time_budget_s: float | None = None,
        max_evals: int = 5,
        max_workers: int | None = None,
        worker_id: str = "one_day_worker_1",
        is_contingency_retry: bool = False,
        failure_class: FailureClass | None = None,
        retry_reason: str | None = None,
        active_survivors_count: int | None = None,
        dataset_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a single fidelity-aware One-Day run with evaluator-gated y_test and chained events."""
        self._assert_mode_authorized()
        st = stage if isinstance(stage, CampaignStage) else CampaignStage(stage)
        fid = _coerce_fidelity(fidelity)
        tier_key = str(budget_tier or "medium").strip().lower()
        pol = get_one_day_tier_resource_policy(fid.value, tier_key)
        eff_budget_s = float(time_budget_s) if time_budget_s is not None else float(pol["time_budget_s"])
        eff_workers = int(max_workers) if max_workers is not None else int(pol["threads"])
        hard_wall_grace_s = float(pol["hard_wall_grace_s"])
        # The official container timeout is budget + hard-wall grace. Reserve
        # its bounded image-inspection call too; the campaign flush buffer is
        # withheld independently by the wall-clock enforcer.
        reserved_runtime_s = eff_budget_s + hard_wall_grace_s + 10.0

        auth = self.enforcer.authorize_attempt(
            stage=st,
            fidelity=fid.value,
            entrant_id=entrant_id,
            dataset_id=dataset_id,
            seed=seed,
            is_retry=is_contingency_retry,
            retry_reason=failure_class or retry_reason,
            active_survivors_count=active_survivors_count,
            estimated_duration_s=reserved_runtime_s,
        )
        attempt_no = auth.attempt_index
        run_id = f"{self.campaign_id}_{st.value}_{fid.value}_{entrant_id}_{dataset_id}_s{seed}_a{attempt_no}"
        t0 = time.perf_counter()
        log_lines: list[str] = [
            f"[{_utc_now()}] protocol={GC2_ONE_DAY_PROTOCOL_VERSION} run={run_id} fidelity={fid.value} officiality={self.officiality}"
        ]

        ds_extra = dict(dataset_meta or {})
        context_bucket = f"{category}:{tier_key}"

        def _emit(ev_type: str, st_lc: RunLifecycleState, label: str, extra: Mapping[str, Any] | None = None) -> None:
            payload: dict[str, Any] = {
                "event_id": f"{run_id}_{ev_type}_{uuid.uuid4().hex[:8]}",
                "timestamp_utc": _utc_now(),
                "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
                "campaign_id": self.campaign_id,
                "run_id": run_id,
                "attempt_number": attempt_no,
                "officiality": self.officiality,
                "stage": st.value,
                "fidelity": fid.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "task_type": task_type,
                "category": category,
                "seed": int(seed),
                "worker_id": worker_id,
                "event_type": ev_type,
                "state": st_lc.value,
                "execution_stage_label": label,
                "progress_measurable": False,
                "progress_pct": None,
                "telemetry": _sample_process_telemetry(elapsed_s=time.perf_counter() - t0, budget_s=eff_budget_s),
            }
            if extra:
                payload["extra"] = dict(extra)
            self.store.append_event(payload)

        def _upsert(st_lc: RunLifecycleState, **kw: Any) -> None:
            rec: dict[str, Any] = {
                "run_id": run_id,
                "campaign_id": self.campaign_id,
                "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
                "officiality": self.officiality,
                "stage": st.value,
                "fidelity": fid.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "task_type": task_type,
                "category": category,
                "budget_tier": tier_key,
                "primary_metric_name": primary_metric,
                "split_kind": split_kind,
                "seed": int(seed),
                "attempt_number": attempt_no,
                "state": st_lc.value,
                "execution_stage_label": st_lc.value,
                "worker_id": worker_id,
                "budget_s": eff_budget_s,
                "updated_utc": _utc_now(),
            }
            for opt_key in ("external_id", "openml_data_id", "dataset_family_key", "pool_role"):
                if opt_key in ds_extra and ds_extra[opt_key] is not None:
                    rec[opt_key] = ds_extra[opt_key]
            rec.update(kw)
            self.store.upsert_run(rec)

        _upsert(RunLifecycleState.QUEUED)
        _emit("RUN_QUEUED", RunLifecycleState.QUEUED, "Queued")
        _upsert(RunLifecycleState.INITIALIZING)
        _emit("CONTAINER_INIT", RunLifecycleState.INITIALIZING, "Initializing")
        _upsert(RunLifecycleState.RUNNING)
        _emit("FIT_STARTED", RunLifecycleState.RUNNING, "Fitting model")

        try:
            with self.enforcer.main_track_slot(entrant_id):
                if self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
                    gc2_runner = self._get_gc2_runner()
                    fit_res = gc2_runner._execute_in_official_container(
                        entrant_id=entrant_id,
                        task_type=task_type,
                        seed=int(seed),
                        budget_tier=tier_key,
                        time_budget_s=eff_budget_s,
                        max_evals=int(max_evals),
                        max_workers=eff_workers,
                        X_train=X_train,
                        y_train=y_train,
                        X_val=X_val,
                        y_val=y_val,
                        X_test=X_test,
                    )
                elif self.custom_executor is not None:
                    fit_res = self.custom_executor(
                        entrant_id=entrant_id,
                        dataset_id=dataset_id,
                        stage=st.value,
                        fidelity=fid.value,
                        task_type=task_type,
                        seed=int(seed),
                        budget_tier=tier_key,
                        time_budget_s=eff_budget_s,
                        max_evals=int(max_evals),
                        max_workers=eff_workers,
                        X_train=X_train,
                        y_train=y_train,
                        X_val=X_val,
                        y_val=y_val,
                        X_test=X_test,
                    )
                else:
                    adapter = build_gc2_adapter(entrant_id)
                    fit_res = adapter.run_task(
                        X_train=X_train,
                        y_train=y_train,
                        X_val=X_val,
                        y_val=y_val,
                        X_test=X_test,
                        task_type=task_type,
                        seed=int(seed),
                        time_budget_s=eff_budget_s,
                        max_evals=int(max_evals),
                        max_workers=eff_workers,
                    )
        except Exception as exc:
            wall_s = time.perf_counter() - t0
            self.enforcer.record_wall_time(wall_s)
            self.scheduler.record_runtime(entrant_id=entrant_id, context_bucket=context_bucket, wall_time_s=wall_s, success=False)
            self.racer.record_observation(
                entrant_id=entrant_id,
                dataset_id=dataset_id,
                fidelity=fid.value,
                skill_score=None,
                outcome_kind=RecordOutcomeKind.ENTRANT_FAILURE.value,
            )
            telem_err = _sample_process_telemetry(elapsed_s=wall_s, budget_s=eff_budget_s)
            fc = FailureClass.MODEL_FAILURE.value
            err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}")
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=round(wall_s, 4),
                peak_rss_mb=telem_err["ram_mb"],
                cpu_pct=telem_err["cpu_pct"],
                error_class=fc,
                error_summary=err_msg,
                leakage_audit_passed=True,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, "Failed (Unhandled exception)", {"failure_class": fc})
            return {
                "run_id": run_id,
                "stage": st.value,
                "fidelity": fid.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "seed": int(seed),
                "category": category,
                "split_kind": split_kind,
                "state": RunLifecycleState.FAILED.value,
                "status": "failed",
                "outcome_kind": RecordOutcomeKind.ENTRANT_FAILURE.value,
                "failure_class": fc,
                "error": err_msg,
                "train_time_s": round(wall_s, 4),
                "budget_s": eff_budget_s,
                "leakage_audit_passed": True,
                **{k: ds_extra[k] for k in ("external_id", "openml_data_id", "dataset_family_key") if k in ds_extra},
            }

        wall_s = time.perf_counter() - t0
        self.enforcer.record_wall_time(wall_s)
        telem = _sample_process_telemetry(elapsed_s=wall_s, budget_s=eff_budget_s)

        if fit_res.status != "ok" or fit_res.y_test_pred is None:
            fc = _resolve_adapter_failure_class(fit_res.status, fit_res.metadata)
            ok_kind = (
                RecordOutcomeKind.INFRA_INVALID.value
                if fc in {c.value for c in ALLOWED_CONTINGENCY_FAILURE_CLASSES}
                else RecordOutcomeKind.ENTRANT_FAILURE.value
            )
            self.scheduler.record_runtime(entrant_id=entrant_id, context_bucket=context_bucket, wall_time_s=wall_s, success=False)
            self.racer.record_observation(
                entrant_id=entrant_id,
                dataset_id=dataset_id,
                fidelity=fid.value,
                skill_score=None,
                outcome_kind=ok_kind,
            )
            err_msg = scrub_secrets(fit_res.error or f"Adapter status={fit_res.status}")
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=fit_res.train_time_s,
                peak_rss_mb=fit_res.peak_rss_mb or telem["ram_mb"],
                cpu_pct=telem["cpu_pct"],
                error_class=fc,
                error_summary=err_msg,
                leakage_audit_passed=True,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, f"Failed ({fit_res.status})", {"failure_class": fc})
            return {
                "run_id": run_id,
                "stage": st.value,
                "fidelity": fid.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "seed": int(seed),
                "category": category,
                "split_kind": split_kind,
                "state": RunLifecycleState.FAILED.value,
                "status": str(fit_res.status),
                "outcome_kind": ok_kind,
                "failure_class": fc,
                "error": err_msg,
                "train_time_s": float(fit_res.train_time_s),
                "budget_s": eff_budget_s,
                "leakage_audit_passed": True,
                **{k: ds_extra[k] for k in ("external_id", "openml_data_id", "dataset_family_key") if k in ds_extra},
            }

        _upsert(RunLifecycleState.EVALUATING)
        _emit("EVALUATION_STARTED", RunLifecycleState.EVALUATING, "Evaluating holdout predictions")
        try:
            metrics = evaluate_gc2_predictions(
                task_type=task_type,
                y_true=y_test,
                y_pred=fit_res.y_test_pred,
                y_proba=fit_res.y_test_proba,
                y_train=y_train,
                primary_metric=primary_metric,
            )
        except Exception as exc:
            fc = FailureClass.INVALID_ARTIFACT.value
            self.scheduler.record_runtime(entrant_id=entrant_id, context_bucket=context_bucket, wall_time_s=wall_s, success=False)
            self.racer.record_observation(
                entrant_id=entrant_id,
                dataset_id=dataset_id,
                fidelity=fid.value,
                skill_score=None,
                outcome_kind=RecordOutcomeKind.ENTRANT_FAILURE.value,
            )
            err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}")
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=fit_res.train_time_s,
                peak_rss_mb=fit_res.peak_rss_mb or telem["ram_mb"],
                cpu_pct=telem["cpu_pct"],
                error_class=fc,
                error_summary=err_msg,
                leakage_audit_passed=True,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, "Evaluation crashed", {"failure_class": fc})
            return {
                "run_id": run_id,
                "stage": st.value,
                "fidelity": fid.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "seed": int(seed),
                "category": category,
                "split_kind": split_kind,
                "state": RunLifecycleState.FAILED.value,
                "status": "failed",
                "outcome_kind": RecordOutcomeKind.ENTRANT_FAILURE.value,
                "failure_class": fc,
                "error": err_msg,
                "train_time_s": float(fit_res.train_time_s),
                "budget_s": eff_budget_s,
                "leakage_audit_passed": True,
                **{k: ds_extra[k] for k in ("external_id", "openml_data_id", "dataset_family_key") if k in ds_extra},
            }

        if metrics.get("status") != "ok":
            fc = _resolve_metric_failure_class(metrics)
            self.scheduler.record_runtime(entrant_id=entrant_id, context_bucket=context_bucket, wall_time_s=wall_s, success=False)
            self.racer.record_observation(
                entrant_id=entrant_id,
                dataset_id=dataset_id,
                fidelity=fid.value,
                skill_score=None,
                outcome_kind=RecordOutcomeKind.ENTRANT_FAILURE.value,
            )
            err_msg = scrub_secrets(str(metrics.get("error") or f"Evaluation failed ({metrics.get('status')})"))
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=fit_res.train_time_s,
                peak_rss_mb=fit_res.peak_rss_mb or telem["ram_mb"],
                cpu_pct=telem["cpu_pct"],
                error_class=fc,
                error_summary=err_msg,
                leakage_audit_passed=True,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, "Evaluation failed", {"failure_class": fc})
            return {
                "run_id": run_id,
                "stage": st.value,
                "fidelity": fid.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "seed": int(seed),
                "category": category,
                "split_kind": split_kind,
                "state": RunLifecycleState.FAILED.value,
                "status": "failed",
                "outcome_kind": RecordOutcomeKind.ENTRANT_FAILURE.value,
                "failure_class": fc,
                "error": err_msg,
                "train_time_s": float(fit_res.train_time_s),
                "budget_s": eff_budget_s,
                "leakage_audit_passed": True,
                **{k: ds_extra[k] for k in ("external_id", "openml_data_id", "dataset_family_key") if k in ds_extra},
            }

        skill = float(metrics["skill_score"])
        raw_val = metrics.get("primary_score")
        bundle_id = f"evb_{run_id}"
        bundle_dir_target = self.evidence_root / bundle_id
        if bundle_dir_target.exists():
            raise FileExistsError(
                f"Write-once immutable evidence bundle already exists for {bundle_id}; refusing overwrite."
            )

        log_lines.append(f"[{_utc_now()}] completed skill_score={skill} raw={raw_val}")
        bundle_officiality = (
            RunOfficiality.SMOKE_NON_OFFICIAL
            if self.mode == ExecutionMode.DEMO_NON_OFFICIAL
            else RunOfficiality.OFFICIAL_SANDBOXED
        )
        results_payload = scrub_secrets(
            {
                "run_id": run_id,
                "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
                "officiality": self.officiality,
                "stage": st.value,
                "fidelity": fid.value,
                "metrics": metrics,
                "adapter_metadata": fit_res.metadata,
                "telemetry": telem,
            }
        )
        bundle = write_immutable_run_bundle(
            output_root=self.evidence_root,
            run_id=bundle_id,
            manifest_payload={
                "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
                "championship": "automl_one_day",
                "campaign_id": self.campaign_id,
                "run_id": bundle_id,
                "parent_run_id": run_id,
                "officiality": self.officiality,
                "stage": st.value,
                "fidelity": fid.value,
                "seeds": [int(seed)],
                "entrants": [entrant_id],
                "entrant_id": entrant_id,
            },
            results_payload=results_payload,
            tabular_rows=[
                {
                    "run_id": run_id,
                    "stage": st.value,
                    "fidelity": fid.value,
                    "entrant_id": entrant_id,
                    "dataset_id": dataset_id,
                    "seed": int(seed),
                    "skill_score": skill,
                }
            ],
            hardware_payload={
                "officiality": self.officiality,
                "cuda_used": False,
                "max_workers": eff_workers,
                "max_concurrent_main_entrants": self.enforcer.max_concurrent_main_entrants,
            },
            log_lines=log_lines,
            officiality=bundle_officiality,
        )
        manifest_loaded = safe_json_loads(bundle.manifest_json.read_text(encoding="utf-8"))
        result_hash = str(manifest_loaded["result_hash"])
        self.store.register_evidence_bundle(
            bundle_id=bundle_id,
            campaign_id=self.campaign_id,
            officiality=self.officiality,
            bundle_dir=bundle.run_dir,
            result_hash=result_hash,
            payload=results_payload,
        )
        _upsert(
            RunLifecycleState.COMPLETED,
            train_time_s=fit_res.train_time_s,
            peak_rss_mb=fit_res.peak_rss_mb or telem["ram_mb"],
            cpu_pct=telem["cpu_pct"],
            score=raw_val,
            skill_score=skill,
            baseline_score=metrics.get("baseline_score"),
            leakage_audit_passed=True,
        )
        _emit(
            "RUN_COMPLETED",
            RunLifecycleState.COMPLETED,
            "Completed",
            {"bundle_id": bundle_id, "skill_score": skill, "fidelity": fid.value},
        )
        self.scheduler.record_runtime(entrant_id=entrant_id, context_bucket=context_bucket, wall_time_s=wall_s, success=True)
        self.racer.record_observation(
            entrant_id=entrant_id,
            dataset_id=dataset_id,
            fidelity=fid.value,
            skill_score=skill,
            outcome_kind=RecordOutcomeKind.VALID.value,
        )
        return {
            "run_id": run_id,
            "stage": st.value,
            "fidelity": fid.value,
            "entrant_id": entrant_id,
            "dataset_id": dataset_id,
            "seed": int(seed),
            "task_type": task_type,
            "category": category,
            "split_kind": split_kind,
            "budget_tier": tier_key,
            "primary_metric_name": primary_metric,
            "state": RunLifecycleState.COMPLETED.value,
            "status": "ok",
            "outcome_kind": RecordOutcomeKind.VALID.value,
            "failure_class": FailureClass.NONE.value,
            "score": raw_val,
            "skill_score": skill,
            "baseline_score": metrics.get("baseline_score"),
            "train_time_s": float(fit_res.train_time_s),
            "budget_s": eff_budget_s,
            "bundle_id": bundle_id,
            "bundle_sha256": result_hash,
            "leakage_audit_passed": True,
            **{k: ds_extra[k] for k in ("external_id", "openml_data_id", "dataset_family_key") if k in ds_extra},
        }

    def run_campaign(
        self,
        *,
        entrants: Sequence[str] | None = None,
        campaign_spec: Mapping[str, Any] | None = None,
        stage_a_datasets: Sequence[Mapping[str, Any]] | None = None,
        stage_b_datasets: Sequence[Mapping[str, Any]] | None = None,
        stage_c_conditions: Sequence[Mapping[str, Any]] | None = None,
        stage_d_cases: Sequence[str] | None = None,
        stage_a_seeds: Sequence[int] | None = None,
        stage_b_seeds: Sequence[int] | None = None,
        dataset_loader: Callable[[Mapping[str, Any], int], dict[str, Any]] | None = None,
        fidelities: Sequence[str] = ("low", "medium", "high"),
        low_calibration_datasets: int = 8,
        medium_calibration_datasets: int = 0,
        time_budget_override_s: Mapping[str, float] | None = None,
        max_evals: int = 5,
        max_workers: int | None = None,
        early_stop_phase2: bool = True,
        run_stage_c: bool = True,
        run_stage_d: bool = True,
    ) -> dict[str, Any]:
        """Run end-to-end One-Day campaign: stratified ordering, multi-fidelity racing, BAI, freeze, Phase-2, Stage C/D."""
        self._assert_mode_authorized()

        loaded_spec: dict[str, Any] | None = None
        if self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
            if campaign_spec is not None:
                raise OneDayValidationError("OFFICIAL_SANDBOXED must load the frozen campaign from the repository.")
            camp_path = self.repo_root / "docs" / "championship" / "one-day" / "campaign_one_day.yaml"
            loaded_spec = load_one_day_spec_file(camp_path)
            validate_one_day_campaign_spec(loaded_spec)
        elif campaign_spec is not None:
            validate_one_day_campaign_spec(campaign_spec)
            loaded_spec = dict(campaign_spec)
        elif stage_a_datasets is None or stage_b_datasets is None:
            camp_path = self.repo_root / "docs" / "championship" / "one-day" / "campaign_one_day.yaml"
            loaded_spec = load_one_day_spec_file(camp_path)
            validate_one_day_campaign_spec(loaded_spec)

        stages_spec = (loaded_spec or {}).get("stages") or {}
        sa_spec = stages_spec.get("stage_a_screening") or {}
        sb_spec = stages_spec.get("stage_b_confirmatory") or {}
        sc_spec = stages_spec.get("stage_c_robustness") or {}
        sd_spec = stages_spec.get("stage_d_independent_replay") or {}

        entrant_list = list(entrants or (loaded_spec or {}).get("entrants_main_track") or [])
        if len(entrant_list) < 2:
            raise OneDayValidationError("At least 2 Main Track entrants are required.")

        raw_sa = list(stage_a_datasets if stage_a_datasets is not None else (sa_spec.get("datasets") or []))
        raw_sb = list(stage_b_datasets if stage_b_datasets is not None else (sb_spec.get("datasets") or []))
        if not raw_sa or not raw_sb:
            raise OneDayValidationError("Both stage_a_datasets (E) and stage_b_datasets (C) must be non-empty.")

        if self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
            def _canonical_rows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
                try:
                    return [json.dumps(dict(row), sort_keys=True, separators=(",", ":"), allow_nan=False) for row in rows]
                except (TypeError, ValueError) as exc:
                    raise OneDayValidationError(f"Official dataset rows are not canonical JSON: {exc}") from exc

            canonical_entrants = list(loaded_spec.get("entrants_main_track") or [])
            if entrant_list != canonical_entrants or len(entrant_list) != 10:
                raise OneDayValidationError("OFFICIAL_SANDBOXED requires the exact frozen set of 10 Main Track entrants.")
            if _canonical_rows(raw_sa) != _canonical_rows(sa_spec.get("datasets") or []):
                raise OneDayValidationError("OFFICIAL_SANDBOXED Stage A rows must exactly match the frozen campaign manifest.")
            if _canonical_rows(raw_sb) != _canonical_rows(sb_spec.get("datasets") or []):
                raise OneDayValidationError("OFFICIAL_SANDBOXED Stage B rows must exactly match the frozen campaign manifest.")
            if dataset_loader is not None:
                raise OneDayValidationError("OFFICIAL_SANDBOXED cannot use a custom dataset_loader.")
            if time_budget_override_s is not None:
                raise OneDayValidationError("OFFICIAL_SANDBOXED cannot override frozen per-tier runtime budgets.")
            if tuple(_coerce_fidelity(f).value for f in fidelities) != ("low", "medium", "high"):
                raise OneDayValidationError("OFFICIAL_SANDBOXED requires the frozen low/medium/high fidelity ladder.")
            if not run_stage_c or not run_stage_d:
                raise OneDayValidationError("OFFICIAL_SANDBOXED must execute both robustness and independent replay stages.")

        sa_seeds = [int(s) for s in (stage_a_seeds or sa_spec.get("seeds") or (101, 202))]
        sb_seeds = [int(s) for s in (stage_b_seeds or sb_spec.get("seeds") or (303, 404))]
        if self.mode == ExecutionMode.OFFICIAL_SANDBOXED and (
            sa_seeds != list(sa_spec.get("seeds") or []) or sb_seeds != list(sb_spec.get("seeds") or [])
        ):
            raise OneDayValidationError("OFFICIAL_SANDBOXED seed policies must exactly match the frozen campaign.")
        if set(sa_seeds) & set(sb_seeds):
            raise OneDayValidationError(f"Stage A and Stage B seeds must be disjoint; overlap={sorted(set(sa_seeds) & set(sb_seeds))}")

        sa_ids = {str(d["dataset_id"]) for d in raw_sa}
        sb_ids = {str(d["dataset_id"]) for d in raw_sb}
        if sa_ids & sb_ids:
            raise OneDayValidationError(f"Stage A and Stage B dataset_ids overlap: {sorted(sa_ids & sb_ids)}")

        sc_conds = list(stage_c_conditions or sc_spec.get("conditions") or _DEFAULT_STAGE_C_CONDITIONS)
        sd_cases = list(stage_d_cases or sd_spec.get("cases") or _DEFAULT_STAGE_D_CASES)
        if self.mode == ExecutionMode.OFFICIAL_SANDBOXED:
            canonical_sc = list(sc_spec.get("conditions") or _DEFAULT_STAGE_C_CONDITIONS)
            canonical_sd = list(sd_spec.get("cases") or _DEFAULT_STAGE_D_CASES)
            if _canonical_rows(sc_conds) != _canonical_rows(canonical_sc):
                raise OneDayValidationError("OFFICIAL_SANDBOXED Stage C conditions must match the frozen campaign.")
            if sd_cases != canonical_sd:
                raise OneDayValidationError("OFFICIAL_SANDBOXED Stage D cases must match the frozen campaign.")

        self.register_campaign(
            status="ACTIVE",
            spec={
                "n_entrants": len(entrant_list),
                "n_stage_a": len(raw_sa),
                "n_stage_b": len(raw_sb),
                "fidelities": list(fidelities),
            },
        )

        # Deterministic, non-outcome-adaptive stratified ordering BEFORE touching any dataset
        ordered_sa = self.scheduler.plan_stratified_order(
            raw_sa,
            campaign_id=self.campaign_id,
            stage=CampaignStage.SCREENING.value,
        )
        ordered_sb = self.scheduler.plan_stratified_order(
            raw_sb,
            campaign_id=self.campaign_id,
            stage=CampaignStage.CONFIRMATORY.value,
        )

        # Manifest index for staged data fallback
        manifest_index: dict[str, Mapping[str, Any]] = {}
        for d in (*ordered_sa, *ordered_sb):
            manifest_index[str(d["dataset_id"])] = d

        split_cache: dict[tuple[str, int], dict[str, Any]] = {}

        def _get_splits(ds_meta: Mapping[str, Any], seed_val: int) -> dict[str, Any]:
            key = (str(ds_meta["dataset_id"]), int(seed_val))
            if key not in split_cache:
                if dataset_loader is not None:
                    split_cache[key] = dataset_loader(ds_meta, int(seed_val))
                else:
                    split_cache[key] = self._load_staged_splits(ds_meta, int(seed_val), manifest_index)
            return split_cache[key]

        def _budget_for(fid_str: str, tier_str: str) -> float:
            if time_budget_override_s and fid_str in time_budget_override_s:
                return float(time_budget_override_s[fid_str])
            return get_one_day_fidelity_budget_s(fid_str, tier_str)

        bai = SequentialBAIEngine(
            entrant_list,
            alpha_elim_skill=self.alpha_elim_skill,
            alpha_elim_reliability=self.alpha_elim_reliability,
            min_datasets_before_elim=self.min_datasets_before_elim,
            min_completion_rate=self.min_completion_rate,
            min_paired_coverage=self.min_paired_coverage,
            scheduled_seeds=sa_seeds,
            max_datasets_per_entrant=len(ordered_sa),
        )

        all_records: list[dict[str, Any]] = []
        phase1_contexts: list[dict[str, Any]] = []
        seen_context_keys: set[tuple[str, int]] = set()
        fid_list = [_coerce_fidelity(f).value for f in fidelities]

        # Phase 1A: Optional low/medium calibration (NEVER eliminates on skill)
        for cal_fid, cal_n in (("low", int(low_calibration_datasets)), ("medium", int(medium_calibration_datasets))):
            if cal_fid not in fid_list or cal_n <= 0:
                continue
            for ds in ordered_sa[: min(cal_n, len(ordered_sa))]:
                if self.enforcer.should_stop_phase1_for_reserve(n_survivors=max(2, len(bai.active_entrants))):
                    break
                tier = str(ds.get("budget_tier") or ds.get("tier") or "medium").lower()
                cat = str(ds.get("category") or "iid_classification")
                seed_cal = sa_seeds[0]
                splits = _get_splits(ds, seed_cal)
                if (str(ds["dataset_id"]), seed_cal) not in seen_context_keys:
                    ctx = extract_training_context(
                        splits["X_train"],
                        splits["y_train"],
                        dataset_id=str(ds["dataset_id"]),
                        task_type=str(ds["task_type"]),
                        category=cat,
                        budget_tier=tier,
                        stage=CampaignStage.SCREENING.value,
                    )
                    phase1_contexts.append(ctx)
                    seen_context_keys.add((str(ds["dataset_id"]), seed_cal))

                src_f = "low" if cal_fid == "medium" else None
                prioritized = self.racer.prioritize_entrants(
                    bai.active_entrants,
                    target_fidelity=cal_fid,
                    source_fidelity=src_f,
                    dataset_id=str(ds["dataset_id"]),
                    seed=seed_cal,
                )
                for eid in prioritized:
                    if self.enforcer.should_stop_phase1_for_reserve(n_survivors=max(2, len(bai.active_entrants))):
                        break
                    try:
                        rec = self._execute_attempt(
                            stage=CampaignStage.SCREENING,
                            fidelity=cal_fid,
                            entrant_id=eid,
                            dataset_id=str(ds["dataset_id"]),
                            task_type=str(ds["task_type"]),
                            seed=seed_cal,
                            X_train=splits["X_train"],
                            y_train=splits["y_train"],
                            X_val=splits["X_val"],
                            y_val=splits["y_val"],
                            X_test=splits["X_test"],
                            y_test=splits["y_test"],
                            primary_metric=str(ds["primary_metric"]),
                            category=cat,
                            split_kind=str(splits.get("split_kind", cat)),
                            budget_tier=tier,
                            time_budget_s=_budget_for(cal_fid, tier),
                            max_evals=max_evals,
                            max_workers=max_workers,
                            active_survivors_count=max(2, len(bai.active_entrants)),
                            dataset_meta=ds,
                        )
                        all_records.append(rec)
                    except BudgetExceededError:
                        break

        # Phase 1B: High-fidelity sequential BAI on Stage A
        phase1_stopped_reason = "completed_stage_a_pool"
        cal_result = None
        for ds in ordered_sa:
            if bai.should_stop_phase1():
                phase1_stopped_reason = "bai_early_stop"
                break
            active_now = bai.active_entrants
            if self.enforcer.should_stop_phase1_for_reserve(n_survivors=max(2, len(active_now))):
                phase1_stopped_reason = "phase2_wall_clock_reservation"
                break

            tier = str(ds.get("budget_tier") or ds.get("tier") or "medium").lower()
            cat = str(ds.get("category") or "iid_classification")
            src_cal = "medium" if "medium" in fid_list and medium_calibration_datasets > 0 else "low"
            if "low" in fid_list:
                cal_result = self.racer.calibrate(source_fidelity=src_cal, target_fidelity="high")
            prioritized_active = self.racer.prioritize_entrants(
                active_now,
                target_fidelity="high",
                source_fidelity=src_cal,
                dataset_id=str(ds["dataset_id"]),
                seed=sa_seeds[0],
                calibration=cal_result,
            )

            reserved_hit = False
            for seed_val in sa_seeds:
                if self.enforcer.should_stop_phase1_for_reserve(n_survivors=max(2, len(prioritized_active))):
                    reserved_hit = True
                    break
                splits = _get_splits(ds, seed_val)
                if (str(ds["dataset_id"]), seed_val) not in seen_context_keys:
                    ctx = extract_training_context(
                        splits["X_train"],
                        splits["y_train"],
                        dataset_id=str(ds["dataset_id"]),
                        task_type=str(ds["task_type"]),
                        category=cat,
                        budget_tier=tier,
                        stage=CampaignStage.SCREENING.value,
                    )
                    phase1_contexts.append(ctx)
                    seen_context_keys.add((str(ds["dataset_id"]), seed_val))

                for eid in prioritized_active:
                    if self.enforcer.should_stop_phase1_for_reserve(n_survivors=max(2, len(prioritized_active))):
                        reserved_hit = True
                        break
                    try:
                        rec = self._execute_attempt(
                            stage=CampaignStage.SCREENING,
                            fidelity="high",
                            entrant_id=eid,
                            dataset_id=str(ds["dataset_id"]),
                            task_type=str(ds["task_type"]),
                            seed=seed_val,
                            X_train=splits["X_train"],
                            y_train=splits["y_train"],
                            X_val=splits["X_val"],
                            y_val=splits["y_val"],
                            X_test=splits["X_test"],
                            y_test=splits["y_test"],
                            primary_metric=str(ds["primary_metric"]),
                            category=cat,
                            split_kind=str(splits.get("split_kind", cat)),
                            budget_tier=tier,
                            time_budget_s=_budget_for("high", tier),
                            max_evals=max_evals,
                            max_workers=max_workers,
                            active_survivors_count=max(2, len(prioritized_active)),
                            dataset_meta=ds,
                        )
                        all_records.append(rec)
                        bai.observe_run(rec, auto_evaluate=False)
                    except BudgetExceededError:
                        reserved_hit = True
                        break
                if reserved_hit:
                    break

            if reserved_hit:
                phase1_stopped_reason = "phase2_wall_clock_reservation"
                break

            bai.evaluate_eliminations()
            if "low" in fid_list:
                cal_result = self.racer.calibrate(source_fidelity=src_cal, target_fidelity="high")

        # Freeze Phase 1 policy strictly before Phase 2 starts
        survivors = bai.get_phase1_survivors()
        phase1_leader = bai.get_empirical_leader()
        self._policy_frozen = True
        self._frozen_policy_snapshot = {
            "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
            "frozen_utc": _utc_now(),
            "phase1_stopped_reason": phase1_stopped_reason,
            "phase1_survivors": list(survivors),
            "phase1_leader": phase1_leader,
            "eliminated_entrants": bai.eliminated_entrants,
            "alpha_conf": self.alpha_conf,
            "rope_delta": self.rope_delta,
            "ordered_stage_b_dataset_ids": [str(d["dataset_id"]) for d in ordered_sb],
        }

        # Phase 2: Reserved Independent Confirmation on Stage B at high fidelity
        eff_min_confirm = min(self.min_confirmation_datasets, len(ordered_sb))
        deadline_reached = False
        n_confirm_completed_datasets = 0
        for ds in ordered_sb:
            if self.enforcer.remaining_wall_clock_s() <= self.enforcer.deadline_flush_buffer_s:
                deadline_reached = True
                break
            tier = str(ds.get("budget_tier") or ds.get("tier") or "medium").lower()
            cat = str(ds.get("category") or "iid_classification")
            for seed_val in sb_seeds:
                if self.enforcer.remaining_wall_clock_s() <= self.enforcer.deadline_flush_buffer_s:
                    deadline_reached = True
                    break
                splits = _get_splits(ds, seed_val)
                for eid in survivors:
                    try:
                        rec = self._execute_attempt(
                            stage=CampaignStage.CONFIRMATORY,
                            fidelity="high",
                            entrant_id=eid,
                            dataset_id=str(ds["dataset_id"]),
                            task_type=str(ds["task_type"]),
                            seed=seed_val,
                            X_train=splits["X_train"],
                            y_train=splits["y_train"],
                            X_val=splits["X_val"],
                            y_val=splits["y_val"],
                            X_test=splits["X_test"],
                            y_test=splits["y_test"],
                            primary_metric=str(ds["primary_metric"]),
                            category=cat,
                            split_kind=str(splits.get("split_kind", cat)),
                            budget_tier=tier,
                            time_budget_s=_budget_for("high", tier),
                            max_evals=max_evals,
                            max_workers=max_workers,
                            dataset_meta={**ds, "pool_role": "phase_2_confirmation"},
                        )
                        all_records.append(rec)
                    except BudgetExceededError:
                        deadline_reached = True
                        break
                if deadline_reached:
                    break
            if deadline_reached:
                break

            n_confirm_completed_datasets += 1
            if early_stop_phase2 and n_confirm_completed_datasets >= eff_min_confirm:
                provisional = evaluate_one_day_confirmation(
                    all_records,
                    eligible_entrants=entrant_list,
                    phase1_survivors=survivors,
                    phase1_leader=phase1_leader,
                    phase1_datasets=[str(d["dataset_id"]) for d in ordered_sa],
                    expected_seeds=sb_seeds,
                    expected_confirmation_datasets=[str(d["dataset_id"]) for d in ordered_sb],
                    alpha_conf=self.alpha_conf,
                    rope_delta=self.rope_delta,
                    min_completion_rate=self.min_completion_rate,
                    min_paired_coverage=self.min_paired_coverage,
                    min_confirmation_datasets=eff_min_confirm,
                    deadline_reached=False,
                )
                if provisional.get("pq_separation_passed") or provisional.get("verdict") == "VERIFIED_TIE":
                    break

        # Stage C Robustness (8 conditions) on confirmation survivors
        if run_stage_c and not deadline_reached and ordered_sb:
            rep_ds = ordered_sb[0]
            rep_tier = str(rep_ds.get("budget_tier") or rep_ds.get("tier") or "small").lower()
            rep_cat = str(rep_ds.get("category") or "iid_classification")
            rep_splits = _get_splits(rep_ds, sb_seeds[0])
            for cond_idx, cond in enumerate(sc_conds[:ONE_DAY_STAGE_C_CONDITIONS_COUNT]):
                if self.enforcer.remaining_wall_clock_s() <= self.enforcer.deadline_flush_buffer_s:
                    deadline_reached = True
                    break
                cond_id = str(cond.get("condition_id") or f"robustness_cond_{cond_idx + 1}")
                X_tr_p, y_tr_p, X_va_p, y_va_p, X_te_p = _apply_stage_c_perturbation(
                    condition_id=cond_id,
                    X_train=rep_splits["X_train"],
                    y_train=rep_splits["y_train"],
                    X_val=rep_splits["X_val"],
                    y_val=rep_splits["y_val"],
                    X_test=rep_splits["X_test"],
                    task_type=str(rep_ds["task_type"]),
                    seed=sb_seeds[0] + cond_idx,
                )
                for eid in survivors:
                    try:
                        rec = self._execute_attempt(
                            stage=CampaignStage.ROBUSTNESS,
                            fidelity="high",
                            entrant_id=eid,
                            dataset_id=f"stage_c_{cond_id}",
                            task_type=str(rep_ds["task_type"]),
                            seed=sb_seeds[0],
                            X_train=X_tr_p,
                            y_train=y_tr_p,
                            X_val=X_va_p,
                            y_val=y_va_p,
                            X_test=X_te_p,
                            y_test=rep_splits["y_test"],
                            primary_metric=str(rep_ds["primary_metric"]),
                            category=rep_cat,
                            split_kind=rep_cat,
                            budget_tier=rep_tier,
                            time_budget_s=_budget_for("high", rep_tier),
                            max_evals=max_evals,
                            max_workers=max_workers,
                        )
                        all_records.append(rec)
                    except BudgetExceededError:
                        deadline_reached = True
                        break
                if deadline_reached:
                    break

        # Stage D Independent Replay on confirmation survivors
        if run_stage_d and not deadline_reached and ordered_sb:
            rep_ds = ordered_sb[0]
            rep_tier = str(rep_ds.get("budget_tier") or rep_ds.get("tier") or "small").lower()
            rep_cat = str(rep_ds.get("category") or "iid_classification")
            rep_splits = _get_splits(rep_ds, sb_seeds[0])
            for case_idx, case_name in enumerate(sd_cases):
                if self.enforcer.remaining_wall_clock_s() <= self.enforcer.deadline_flush_buffer_s:
                    deadline_reached = True
                    break
                for eid in survivors:
                    try:
                        rec = self._execute_attempt(
                            stage=CampaignStage.INDEPENDENT_REPLAY,
                            fidelity="high",
                            entrant_id=eid,
                            dataset_id=f"stage_d_{case_name}",
                            task_type=str(rep_ds["task_type"]),
                            seed=sb_seeds[0] + case_idx + 1000,
                            X_train=rep_splits["X_train"],
                            y_train=rep_splits["y_train"],
                            X_val=rep_splits["X_val"],
                            y_val=rep_splits["y_val"],
                            X_test=rep_splits["X_test"],
                            y_test=rep_splits["y_test"],
                            primary_metric=str(rep_ds["primary_metric"]),
                            category=rep_cat,
                            split_kind=rep_cat,
                            budget_tier=rep_tier,
                            time_budget_s=_budget_for("high", rep_tier),
                            max_evals=max_evals,
                            max_workers=max_workers,
                        )
                        all_records.append(rec)
                    except BudgetExceededError:
                        deadline_reached = True
                        break
                if deadline_reached:
                    break

        confirmation = evaluate_one_day_confirmation(
            all_records,
            eligible_entrants=entrant_list,
            phase1_survivors=survivors,
            phase1_leader=phase1_leader,
            phase1_datasets=[str(d["dataset_id"]) for d in ordered_sa],
            expected_seeds=sb_seeds,
            expected_confirmation_datasets=[str(d["dataset_id"]) for d in ordered_sb],
            alpha_conf=self.alpha_conf,
            rope_delta=self.rope_delta,
            min_completion_rate=self.min_completion_rate,
            min_paired_coverage=self.min_paired_coverage,
            min_confirmation_datasets=eff_min_confirm,
            deadline_reached=deadline_reached or self.enforcer.deadline_reached,
        )

        chain = self.store.verify_event_chain()
        final_status = "DEADLINE_STOPPED" if (deadline_reached or self.enforcer.deadline_reached) else "COMPLETED"
        self.register_campaign(
            status=final_status,
            spec={
                "verdict": confirmation["verdict"],
                "phase1_survivors": survivors,
                "n_runs_recorded": len(all_records),
            },
        )

        feasibility_summary = model_24h_feasibility(
            n_entrants=len(entrant_list),
            n_stage_a_datasets=len(ordered_sa),
            n_stage_b_datasets=len(ordered_sb),
            n_seeds_phase1=len(sa_seeds),
            n_seeds_phase2=len(sb_seeds),
            min_confirmation_datasets=max(ONE_DAY_MIN_CONFIRMATION_DATASETS, eff_min_confirm),
            n_mc_samples=100,
        )

        return {
            "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
            "campaign_id": self.campaign_id,
            "officiality": self.officiality,
            "verdict": confirmation["verdict"],
            "confirmation": confirmation,
            "phase1_summary": bai.summary(),
            "policy_frozen": self._policy_frozen,
            "frozen_policy_snapshot": self._frozen_policy_snapshot,
            "calibration_low_to_high": cal_result.__dict__ if cal_result is not None else None,
            "phase1_contexts_count": len(phase1_contexts),
            "scheduler_summary": self.scheduler.summary(),
            "budget_snapshot": self.enforcer.snapshot(),
            "event_chain_valid": chain["valid"],
            "event_chain": chain,
            "feasibility_summary": feasibility_summary,
            "total_runs_executed": len(all_records),
            "records": all_records,
        }


__all__ = [
    "ExecutionMode",
    "OneDayAttemptAuthorization",
    "OneDayBudgetEnforcer",
    "OneDayCampaignRunner",
    "evaluate_one_day_preflight",
]
