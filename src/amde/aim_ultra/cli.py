"""UX-001: Unified Read-Only Control-Plane CLI Projection & Bounded Slice Runner.

Subcommands:
  - `status --work-dir <dir> [--verify] [--json]`
  - `ledger --work-dir <dir> [--limit N] [--verify] [--json]`
  - `failures --work-dir <dir> [--category ...] [--limit N] [--json]`
  - `amf [--catalog <json>] [--work-dir <dir>] [--json]`
  - `resources [--json]`
  - `kaggle [--json]`
  - `run-slice --work-dir <dir> [--rounds N] [--seed S] [--max-evals M] [--slice unified|discovery|amf] [--json]`

Security & honesty guarantees:
- Read-only inspection commands NEVER create missing SQLite databases or files,
  NEVER read/print/expose credential values (`KAGGLE_*`, tokens, keys), and
  ALWAYS reject path traversal (`..`), Windows reserved names, and ancestor/leaf symlinks.
- All `--json` outputs are strict RFC 8259 sorted-key JSON (`allow_nan=False`),
  verified against `FORBIDDEN_PAYLOAD_KEYS`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sqlite3
import sys
from typing import Any, Mapping, Sequence

from .contracts import (
    AimUltraError,
    BrokenChainError,
    ContractValidationError,
    GENESIS_HASH,
    ModelProvenanceKind,
    SCHEMA_VERSION,
    TamperDetectedError,
    VerificationPolicy,
    WINDOWS_RESERVED_NAMES,
    require_int_not_bool,
    safe_json_dumps,
    scan_forbidden_keys,
    sha256_canonical,
    strict_json_loads,
    utc_now_iso,
)
from .failure_atlas import FailureAtlas, FailureCategory
from .providers.connectors import create_default_provider_registry
from .providers.kaggle import KaggleProviderAdapter
from .resource_v2 import ResourceControllerV2, probe_host_resources, profile_dev_workstation

_MAX_READ_BYTES = 32 * 1024 * 1024
_WINDOWS_RESERVED: frozenset[str] = WINDOWS_RESERVED_NAMES


def validate_cli_path(
    raw_path: str,
    *,
    field_name: str = "path",
    must_exist: bool = False,
    expect_kind: str | None = None,
) -> Path:
    """Validate a CLI path against traversal, reserved names, and ancestor/leaf symlinks."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ContractValidationError(f"{field_name} must be a non-empty path string")
    if "\x00" in raw_path:
        raise ContractValidationError(f"NUL byte rejected in {field_name}")
    if raw_path != raw_path.strip():
        raise ContractValidationError(f"Leading/trailing whitespace rejected in {field_name}: {raw_path!r}")
    if raw_path.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise ContractValidationError(f"Unsafe {field_name}: {raw_path!r}")

    p = Path(raw_path)
    if p.is_absolute():
        parts_to_check = p.parts[1:]
        cur = Path(p.anchor) if p.anchor else Path("/")
        if cur.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at {field_name} root: {cur}")
    else:
        if ":" in raw_path:
            raise ContractValidationError(f"Drive-relative or ADS path rejected in {field_name}: {raw_path!r}")
        parts_to_check = p.parts
        cur = Path()

    cwd_cur = Path.cwd()
    for part in parts_to_check:
        if part in ("", "."):
            continue
        if part == "..":
            raise TamperDetectedError(f"Path traversal ('..') rejected in {field_name}: {raw_path!r}")
        if ":" in part:
            raise ContractValidationError(f"ADS path rejected in {field_name}: {raw_path!r}")
        stem = part.rstrip(" .").split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED:
            raise ContractValidationError(f"Reserved Windows name rejected in {field_name}: {part!r}")
        cur = cur / part
        if cur.is_symlink():
            raise TamperDetectedError(f"Symlink rejected in {field_name}: {cur}")
        if not p.is_absolute():
            cwd_cur = cwd_cur / part
            if cwd_cur.is_symlink():
                raise TamperDetectedError(f"Symlink rejected in {field_name}: {cwd_cur}")

    if p.is_symlink():
        raise TamperDetectedError(f"Symlink rejected at {field_name}: {p}")
    resolved = p.resolve(strict=False)
    if must_exist and not resolved.exists():
        raise ContractValidationError(f"{field_name} does not exist: {p}")
    if resolved.exists():
        if expect_kind == "dir" and not resolved.is_dir():
            raise ContractValidationError(f"{field_name} must be a directory: {p}")
        if expect_kind == "file" and not resolved.is_file():
            raise ContractValidationError(f"{field_name} must be a regular file: {p}")
    return resolved


def _read_bounded_json(path: Path, *, field_name: str) -> Any:
    validate_cli_path(str(path), field_name=field_name, must_exist=True, expect_kind="file")
    size = path.stat().st_size
    if size > _MAX_READ_BYTES:
        raise ContractValidationError(f"{field_name} exceeds {_MAX_READ_BYTES} bytes ({size} bytes)")
    text = path.read_text(encoding="utf-8")
    return strict_json_loads(text, max_bytes=_MAX_READ_BYTES)


def _locate_wal_db(work_dir: Path) -> Path:
    return work_dir / "ledger" / "aim_ultra_events.sqlite"


def _locate_atlas_db(work_dir: Path) -> Path:
    return work_dir / "failure_atlas" / "failures.sqlite"


def _inspect_knowledge_snapshot(work_dir: Path) -> dict[str, Any]:
    """Read-only inspection of persisted ContinualKnowledgeStore snapshots if present."""
    candidates = [
        work_dir / "memory" / "knowledge_snapshot.json",
        work_dir / "memory_snapshot.json",
        work_dir / "knowledge" / "snapshot.json",
    ]
    for cand in candidates:
        if cand.exists() or cand.is_symlink():
            data = _read_bounded_json(cand, field_name="knowledge_snapshot")
            if isinstance(data, Mapping):
                return {
                    "present": True,
                    "source": str(cand),
                    "version": data.get("version"),
                    "verified_count": len(data.get("verified_entries", {})) if isinstance(data.get("verified_entries"), Mapping) else None,
                    "quarantined_count": len(data.get("quarantine", [])) if isinstance(data.get("quarantine"), list) else None,
                    "state_sha256": data.get("state_sha256"),
                }

    sqlite_candidates = [
        work_dir / "memory" / "knowledge.sqlite",
        work_dir / "memory" / "continual_memory.sqlite",
    ]
    for db_cand in sqlite_candidates:
        if db_cand.exists() or db_cand.is_symlink():
            validate_cli_path(str(db_cand), field_name="knowledge_db", must_exist=True, expect_kind="file")
            conn = sqlite3.connect(f"{db_cand.as_uri()}?mode=ro", uri=True)
            try:
                tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()]
                return {"present": True, "source": str(db_cand), "tables": sorted(tables)}
            finally:
                conn.close()

    return {"present": False}


def _inspect_scheduler_state(work_dir: Path) -> dict[str, Any]:
    for cand in (
        work_dir / "scheduler" / "state.json",
        work_dir / "scheduler_state.json",
    ):
        if cand.exists() or cand.is_symlink():
            data = _read_bounded_json(cand, field_name="scheduler_state")
            if isinstance(data, Mapping):
                return {"present": True, "source": str(cand), "state": dict(data)}
    return {"present": False}


def project_resources() -> dict[str, Any]:
    ctrl = ResourceControllerV2(profile_dev_workstation(), disk_root=Path.cwd())
    mem_report = ctrl.verify_enforcement()
    host_state = probe_host_resources(Path.cwd())
    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "resources",
        "captured_at": utc_now_iso(),
        "profile": ctrl.profile.to_dict(),
        "memory_report": mem_report.to_dict(),
        "host_resources": host_state.to_dict(),
        "controller_snapshot": ctrl.snapshot(),
        "controller_totals": ctrl.snapshot_totals(),
    }
    scan_forbidden_keys(payload)
    return payload


def project_kaggle() -> dict[str, Any]:
    adapter = KaggleProviderAdapter()
    auth = adapter.inspect_auth_status()
    ready = bool(auth.configured and auth.cli_available)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "kaggle",
        "captured_at": utc_now_iso(),
        "auth_status": auth.to_dict(),
        "live_execution_status": "READY_OPT_IN_ONLY" if ready else "BLOCKED_BY_ENVIRONMENT",
        "secrets_exposed": False,
    }
    scan_forbidden_keys(payload)
    return payload


def project_providers() -> dict[str, Any]:
    registry = create_default_provider_registry()
    statuses = registry.inspect_all_auth_status()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "providers",
        "captured_at": utc_now_iso(),
        "registered_providers": list(registry.list_providers()),
        "providers": statuses,
        "secrets_exposed": False,
    }
    scan_forbidden_keys(payload)
    return payload


def _read_wal_ro(
    wal_path: Path,
    *,
    verify: bool = False,
    limit: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]:
    """Read WAL fast_head, optional chain verification, and recent events via pure ?mode=ro SQLite URI."""
    conn = sqlite3.connect(f"{wal_path.as_uri()}?mode=ro", uri=True)
    try:
        meta_row = conn.execute(
            "SELECT head_seq, head_sha256, updated_at FROM ledger_meta WHERE id = 1;"
        ).fetchone()
        if meta_row is None:
            raise BrokenChainError("ledger_meta row missing")
        meta_seq = int(meta_row[0])
        meta_sha = str(meta_row[1])
        head = {
            "head_seq": meta_seq,
            "head_sha256": meta_sha,
            "updated_at": str(meta_row[2]),
            "full_history_verified": False,
        }

        chain_check: dict[str, Any] | None = None
        if verify:
            expected_prev = GENESIS_HASH
            count = 0
            cur = conn.execute(
                "SELECT seq, schema_version, prev_sha256, ts, event_type, actor_role, payload_json, event_sha256 "
                "FROM events ORDER BY seq ASC;"
            )
            for row in cur:
                count += 1
                seq, sv, prev_sha, ts, etype, arole, pjson, rec_sha = row
                if isinstance(seq, bool) or int(seq) != count:
                    raise BrokenChainError(f"Non-monotonic seq at position {count}: got {seq!r}")
                if str(prev_sha) != expected_prev:
                    raise BrokenChainError(f"Chain break at seq {count}: prev_sha256 mismatch")
                try:
                    payload_obj = strict_json_loads(str(pjson), max_bytes=_MAX_READ_BYTES)
                except Exception as exc:
                    raise BrokenChainError(f"Invalid payload_json at seq {count}: {exc}") from exc
                body = {
                    "schema_version": sv,
                    "seq": int(seq),
                    "prev_sha256": prev_sha,
                    "ts": ts,
                    "event_type": etype,
                    "actor_role": arole,
                    "payload": payload_obj,
                }
                recomputed = sha256_canonical(body)
                if str(rec_sha) != recomputed:
                    raise BrokenChainError(f"Event tampered at seq {count}: {rec_sha} != {recomputed}")
                expected_prev = recomputed

            head_sha = expected_prev if count > 0 else GENESIS_HASH
            if meta_seq != count or meta_sha != head_sha:
                raise BrokenChainError(
                    f"ledger_meta mismatch: meta=({meta_seq}, {meta_sha}) != stream=({count}, {head_sha})"
                )
            anchor_verified: bool | None = None
            anchor_path = wal_path.with_suffix(".anchor.json")
            if anchor_path.exists() and not anchor_path.is_symlink():
                anchor = strict_json_loads(anchor_path.read_text(encoding="utf-8"), max_bytes=_MAX_READ_BYTES)
                anchor_verified = (
                    int(anchor.get("ledger_seq", -1)) == count and anchor.get("head_sha256") == head_sha
                )
            chain_check = {
                "valid": True,
                "count": count,
                "head_sha256": head_sha,
                "full_history_verified": True,
                "anchor_verified": anchor_verified,
            }

        events: list[dict[str, Any]] = []
        if limit is not None:
            rows = conn.execute(
                "SELECT seq, event_id, ts, event_type, actor_role, payload_json, event_sha256 "
                "FROM events ORDER BY seq DESC LIMIT ?;",
                (limit,),
            ).fetchall()
            for seq, eid, ts, etype, arole, pjson, esha in reversed(rows):
                parsed_payload = strict_json_loads(str(pjson), max_bytes=_MAX_READ_BYTES)
                events.append(
                    {
                        "seq": int(seq),
                        "event_id": str(eid),
                        "ts": str(ts),
                        "event_type": str(etype),
                        "actor_role": str(arole),
                        "payload": parsed_payload,
                        "event_sha256": str(esha),
                    }
                )
        return head, chain_check, events
    finally:
        conn.close()


def _read_atlas_ro(
    atlas_path: Path,
    *,
    category: FailureCategory | None = None,
    limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read FailureAtlas summary and verified records via pure ?mode=ro SQLite URI."""
    conn = sqlite3.connect(f"{atlas_path.as_uri()}?mode=ro", uri=True)
    try:
        sum_rows = conn.execute("SELECT category, component, ledger_status FROM failures;").fetchall()
        by_cat = Counter(r[0] for r in sum_rows)
        by_comp = Counter(r[1] for r in sum_rows)
        by_lstat = Counter(r[2] for r in sum_rows)
        summary = {
            "total": len(sum_rows),
            "by_category": dict(sorted(by_cat.items())),
            "by_component": dict(sorted(by_comp.items())),
            "by_ledger_status": dict(sorted(by_lstat.items())),
        }

        records: list[dict[str, Any]] = []
        if limit is not None:
            where = " WHERE category = ?" if category is not None else ""
            params: tuple[Any, ...] = (category.value,) if category is not None else ()
            rows = conn.execute(
                f"SELECT failure_id, category, component, task_family, recorded_at, "
                f"record_sha256, record_json, ledger_status, ledger_event_id, ledger_seq "
                f"FROM failures{where} ORDER BY recorded_at ASC, failure_id ASC;",
                params,
            ).fetchall()
            for fid, col_cat, col_comp, col_tfam, col_ts, stored_sha, rjson, lstatus, leid, lseq in rows:
                parsed = FailureAtlas._verify_row_integrity(
                    str(fid), col_cat, col_comp, col_tfam, col_ts, str(stored_sha), str(rjson)
                )
                enriched = dict(parsed)
                enriched["_custody"] = {
                    "record_sha256": str(stored_sha),
                    "ledger_status": str(lstatus),
                    "ledger_event_id": leid,
                    "ledger_seq": lseq,
                }
                records.append(enriched)
            records = records[-limit:]
        return summary, records
    finally:
        conn.close()


def project_ledger(work_dir: str | Path, *, limit: int = 20, verify: bool = False) -> dict[str, Any]:
    limit_val = require_int_not_bool(limit, "limit", min_value=1, max_value=10_000)
    root = validate_cli_path(str(work_dir), field_name="work_dir", must_exist=False, expect_kind="dir")
    wal_path = _locate_wal_db(root)
    if not wal_path.exists() and not wal_path.is_symlink():
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "command": "ledger",
            "work_dir": str(root),
            "present": False,
            "ledger_path": str(wal_path),
            "fast_head": None,
            "chain_verification": None,
            "events": [],
        }
        scan_forbidden_keys(payload)
        return payload

    validate_cli_path(str(wal_path), field_name="wal_ledger", must_exist=True, expect_kind="file")
    head, chain_check, events = _read_wal_ro(wal_path, verify=verify, limit=limit_val)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "ledger",
        "work_dir": str(root),
        "present": True,
        "ledger_path": str(wal_path),
        "fast_head": head,
        "chain_verification": chain_check,
        "limit": limit_val,
        "events": events,
    }
    scan_forbidden_keys(payload)
    return payload


def project_failures(
    work_dir: str | Path,
    *,
    category: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    limit_val = require_int_not_bool(limit, "limit", min_value=1, max_value=10_000)
    cat_enum: FailureCategory | None = None
    if category is not None:
        try:
            cat_enum = FailureCategory(category.strip().upper())
        except ValueError as exc:
            raise ContractValidationError(
                f"Unknown failure category {category!r}; allowed={[c.value for c in FailureCategory]}"
            ) from exc

    root = validate_cli_path(str(work_dir), field_name="work_dir", must_exist=False, expect_kind="dir")
    atlas_path = _locate_atlas_db(root)
    if not atlas_path.exists() and not atlas_path.is_symlink():
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "command": "failures",
            "work_dir": str(root),
            "present": False,
            "atlas_path": str(atlas_path),
            "summary": {"total": 0, "by_category": {}, "by_component": {}, "by_ledger_status": {}},
            "records": [],
        }
        scan_forbidden_keys(payload)
        return payload

    validate_cli_path(str(atlas_path), field_name="failure_atlas", must_exist=True, expect_kind="file")
    summary, records = _read_atlas_ro(atlas_path, category=cat_enum, limit=limit_val)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "failures",
        "work_dir": str(root),
        "present": True,
        "atlas_path": str(atlas_path),
        "category_filter": None if cat_enum is None else cat_enum.value,
        "summary": summary,
        "records": records,
    }
    scan_forbidden_keys(payload)
    return payload


def project_amf(
    *,
    catalog_path: str | Path | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    from .amf import LicensePolicy, ModelCard, ModelRegistry  # Lazy import: avoid eager NumPy on CLI startup

    policy = LicensePolicy()
    catalog_summary: dict[str, Any] | None = None
    if catalog_path is not None:
        raw_cat = _read_bounded_json(Path(catalog_path), field_name="catalog")
        if isinstance(raw_cat, Mapping):
            entries = raw_cat.get("models", [])
        elif isinstance(raw_cat, list):
            entries = raw_cat
        else:
            raise ContractValidationError("AMF catalog JSON must be a list or mapping with 'models'")
        if not isinstance(entries, list):
            raise ContractValidationError("AMF catalog 'models' must be a list")

        reg = ModelRegistry(license_policy=policy)
        reports: list[dict[str, Any]] = []
        eligible_count = 0
        for idx, item in enumerate(entries):
            if not isinstance(item, Mapping):
                raise ContractValidationError(f"AMF catalog entry[{idx}] must be a mapping")
            prov = item.get("provenance_kind", ModelProvenanceKind.FIXTURE_SIMULATED.value)
            card = ModelCard(
                model_id=str(item["model_id"]),
                family=str(item.get("family", "unknown")),
                architecture=str(item.get("architecture", "unknown")),
                version=str(item.get("version", "1.0.0")),
                source_provider=str(item.get("source_provider", "catalog")),
                artifact_ref=str(item.get("artifact_ref", f"catalog://{item['model_id']}")),
                license_id=str(item["license_id"]),
                permitted_usage=tuple(str(u) for u in item.get("permitted_usage", ("research", "evaluation"))),
                provenance_kind=ModelProvenanceKind(prov),
                weight_sha256=item.get("weight_sha256"),
                tokenizer_sha256=item.get("tokenizer_sha256"),
                parameter_count=item.get("parameter_count"),
                context_length=item.get("context_length"),
                capabilities=tuple(str(c) for c in item.get("capabilities", ())),
                supported_hardware=tuple(str(h) for h in item.get("supported_hardware", ("cpu",))),
                supported_runtimes=tuple(str(r) for r in item.get("supported_runtimes", ("numpy",))),
                quantization_format=str(item.get("quantization_format", "fp32")),
                estimated_ram_mib=item.get("estimated_ram_mib"),
                estimated_cost_per_1k_tokens_usd=float(item.get("estimated_cost_per_1k_tokens_usd", 0.0)),
            )
            reg.discover(card)
            elig = reg.check_eligibility(card.model_id)
            if elig.eligible:
                eligible_count += 1
            reports.append(
                {
                    "model_id": card.model_id,
                    "license_id": card.license_id,
                    "provenance_kind": card.provenance_kind.value,
                    "eligible": elig.eligible,
                    "reasons": list(elig.reasons),
                }
            )
        catalog_summary = {
            "catalog_path": str(Path(catalog_path)),
            "model_count": len(reports),
            "eligible_count": eligible_count,
            "ineligible_count": len(reports) - eligible_count,
            "models": reports,
        }

    work_dir_summary: dict[str, Any] | None = None
    if work_dir is not None:
        root = validate_cli_path(str(work_dir), field_name="work_dir", must_exist=False, expect_kind="dir")
        amf_events: list[dict[str, Any]] = []
        wal_candidates = [root / "amf_ledger" / "amf_events.sqlite", _locate_wal_db(root)]
        wal_path = next((p for p in wal_candidates if p.exists() or p.is_symlink()), wal_candidates[0])
        if wal_path.exists() and not wal_path.is_symlink():
            validate_cli_path(str(wal_path), field_name="wal_ledger", must_exist=True, expect_kind="file")
            conn = sqlite3.connect(f"{wal_path.as_uri()}?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    "SELECT seq, ts, event_type, actor_role, payload_json "
                    "FROM events WHERE event_type LIKE 'AMF_%' ORDER BY seq DESC LIMIT 50;"
                ).fetchall()
            finally:
                conn.close()
            for seq, ts, etype, arole, pjson in reversed(rows):
                amf_events.append(
                    {
                        "seq": int(seq),
                        "ts": str(ts),
                        "event_type": str(etype),
                        "actor_role": str(arole),
                        "payload": strict_json_loads(str(pjson), max_bytes=_MAX_READ_BYTES),
                    }
                )
        amf_jsonl = root / "amf_ledger" / "events.jsonl"
        jsonl_count = 0
        if amf_jsonl.exists() or amf_jsonl.is_symlink():
            validate_cli_path(str(amf_jsonl), field_name="amf_jsonl", must_exist=True, expect_kind="file")
            if amf_jsonl.stat().st_size <= _MAX_READ_BYTES:
                jsonl_count = sum(1 for ln in amf_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
        work_dir_summary = {
            "work_dir": str(root),
            "wal_amf_event_count": len(amf_events),
            "wal_amf_events": amf_events,
            "amf_jsonl_present": amf_jsonl.exists(),
            "amf_jsonl_event_count": jsonl_count,
        }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "amf",
        "captured_at": utc_now_iso(),
        "license_policy": policy.to_dict(),
        "catalog": catalog_summary,
        "work_dir_amf": work_dir_summary,
    }
    scan_forbidden_keys(payload)
    return payload


def project_status(work_dir: str | Path, *, verify: bool = False) -> dict[str, Any]:
    root = validate_cli_path(str(work_dir), field_name="work_dir", must_exist=False, expect_kind="dir")
    wal_path = _locate_wal_db(root)
    if wal_path.exists() or wal_path.is_symlink():
        validate_cli_path(str(wal_path), field_name="wal_ledger", must_exist=True, expect_kind="file")
        head, chain_verify, _ = _read_wal_ro(wal_path, verify=verify, limit=None)
        ledger_info: dict[str, Any] = {
            "present": True,
            "path": str(wal_path),
            "fast_head": head,
            "chain_verification": chain_verify,
        }
    else:
        ledger_info = {"present": False, "path": str(wal_path), "fast_head": None, "chain_verification": None}

    atlas_path = _locate_atlas_db(root)
    if atlas_path.exists() or atlas_path.is_symlink():
        validate_cli_path(str(atlas_path), field_name="failure_atlas", must_exist=True, expect_kind="file")
        atlas_summary, _ = _read_atlas_ro(atlas_path, limit=None)
        atlas_info: dict[str, Any] = {
            "present": True,
            "path": str(atlas_path),
            **atlas_summary,
        }
    else:
        atlas_info = {"present": False, "path": str(atlas_path), "total": 0}

    knowledge_info = _inspect_knowledge_snapshot(root)
    scheduler_info = _inspect_scheduler_state(root)

    disk_root = root if root.exists() else Path.cwd()
    ctrl = ResourceControllerV2(profile_dev_workstation(), disk_root=disk_root)
    mem_report = ctrl.verify_enforcement()
    kaggle_auth = KaggleProviderAdapter().inspect_auth_status()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "status",
        "captured_at": utc_now_iso(),
        "work_dir": str(root),
        "work_dir_exists": root.exists(),
        "ledger": ledger_info,
        "failure_atlas": atlas_info,
        "knowledge_store": knowledge_info,
        "scheduler": scheduler_info,
        "resources": {
            "controller_snapshot": ctrl.snapshot(),
            "memory_report": mem_report.to_dict(),
        },
        "kaggle": kaggle_auth.to_dict(),
    }
    scan_forbidden_keys(payload)
    return payload


def run_slice_command(
    work_dir: str | Path,
    *,
    rounds: int = 1,
    seed: int = 42,
    max_evals: int = 5,
    slice_kind: str = "unified",
) -> dict[str, Any]:
    root = validate_cli_path(str(work_dir), field_name="work_dir", must_exist=False, expect_kind="dir")
    n_rounds = require_int_not_bool(rounds, "rounds", min_value=1, max_value=20)
    seed_val = require_int_not_bool(seed, "seed")
    eval_cap = require_int_not_bool(max_evals, "max_evals", min_value=1, max_value=32)

    if slice_kind == "discovery":
        from .workflows import run_discovery_vertical_slice  # Lazy import: avoid eager sklearn via amde.v6

        res = run_discovery_vertical_slice(root, seed=seed_val)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "command": "run-slice",
            "slice_kind": "discovery",
            "work_dir": str(root),
            "result": res,
        }
        scan_forbidden_keys(payload)
        return payload

    if slice_kind == "amf":
        from .workflows import run_amf_vertical_slice  # Lazy import

        res = run_amf_vertical_slice(root)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "command": "run-slice",
            "slice_kind": "amf",
            "work_dir": str(root),
            "result": res,
        }
        scan_forbidden_keys(payload)
        return payload

    if slice_kind != "unified":
        raise ContractValidationError(f"Unsupported slice kind: {slice_kind!r}")

    from .discovery_loop import UnifiedDiscoveryEngine  # Lazy import: avoid ~2.8s sklearn import on --help/status

    policy = VerificationPolicy(property_test_trials=4, property_test_seed=seed_val, require_formal_bounds=False)
    cycles: list[dict[str, Any]] = []
    with UnifiedDiscoveryEngine(root, verification_policy=policy) as engine:
        for idx in range(n_rounds):
            cyc = engine.run_cycle(
                round_id=f"cli_r{idx + 1}",
                seed=seed_val + idx,
                max_evals=eval_cap,
                use_world_model=True,
                update_world_model=True,
                use_portfolio_tracks=True,
            )
            cycles.append(
                {
                    "round_id": cyc["round_id"],
                    "split_role": cyc["split_role"],
                    "strategic_mode": cyc["strategic_mode"],
                    "consensus_is_proof": cyc["consensus_is_proof"],
                    "candidates_total": cyc["candidates_total"],
                    "candidates_executed": cyc["candidates_executed"],
                    "candidates_verified_pass": cyc["candidates_verified_pass"],
                    "candidates_failed_or_quarantined": cyc["candidates_failed_or_quarantined"],
                    "best_verified_score": cyc["best_verified_score"],
                }
            )
        snap = engine.status_snapshot()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "run-slice",
        "slice_kind": "unified",
        "work_dir": str(root),
        "rounds": n_rounds,
        "cycles": cycles,
        "status_snapshot": snap,
    }
    scan_forbidden_keys(payload)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amde-aim-ultra",
        description="AIM ULTRA Unified Read-Only Control-Plane CLI & Slice Runner (UX-001)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="Project WAL, FailureAtlas, Memory, Resources, Scheduler & Kaggle status.")
    p_status.add_argument("--work-dir", required=True)
    p_status.add_argument("--verify", action="store_true", help="Run full streaming WAL verification.")
    p_status.add_argument("--json", action="store_true")

    p_ledger = sub.add_parser("ledger", help="Inspect WAL event ledger head and recent events.")
    p_ledger.add_argument("--work-dir", required=True)
    p_ledger.add_argument("--limit", type=int, default=20)
    p_ledger.add_argument("--verify", action="store_true")
    p_ledger.add_argument("--json", action="store_true")

    p_fail = sub.add_parser("failures", help="Inspect FailureAtlas summary and negative-evidence records.")
    p_fail.add_argument("--work-dir", required=True)
    p_fail.add_argument("--category", default=None)
    p_fail.add_argument("--limit", type=int, default=50)
    p_fail.add_argument("--json", action="store_true")

    p_amf = sub.add_parser("amf", help="Inspect AMF catalog eligibility and/or work-dir AMF lifecycle events.")
    p_amf.add_argument("--catalog", default=None)
    p_amf.add_argument("--work-dir", default=None)
    p_amf.add_argument("--json", action="store_true")

    p_res = sub.add_parser("resources", help="Project ResourceControllerV2 & 6-metric MemoryReport.")
    p_res.add_argument("--json", action="store_true")

    p_kag = sub.add_parser("kaggle", help="Inspect Kaggle auth/CLI availability (presence-only, zero secrets).")
    p_kag.add_argument("--json", action="store_true")

    p_prov = sub.add_parser("providers", help="Inspect all registered external providers (presence-only, zero secrets).")
    p_prov.add_argument("--json", action="store_true")

    p_slice = sub.add_parser("run-slice", help="Run bounded UnifiedDiscoveryEngine or vertical slice.")
    p_slice.add_argument("--work-dir", required=True)
    p_slice.add_argument("--rounds", type=int, default=1)
    p_slice.add_argument("--seed", type=int, default=42)
    p_slice.add_argument("--max-evals", type=int, default=5)
    p_slice.add_argument("--slice", choices=["unified", "discovery", "amf"], default="unified")
    p_slice.add_argument("--json", action="store_true")

    return parser


def _emit(payload: Mapping[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(safe_json_dumps(dict(payload), indent=2, sort_keys=True))
    else:
        cmd = payload.get("command", "aim-ultra")
        print(f"[aim-ultra:{cmd}]")
        print(safe_json_dumps(dict(payload), indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "json", False))

    try:
        if args.cmd == "status":
            payload = project_status(args.work_dir, verify=bool(args.verify))
        elif args.cmd == "ledger":
            payload = project_ledger(args.work_dir, limit=args.limit, verify=bool(args.verify))
        elif args.cmd == "failures":
            payload = project_failures(args.work_dir, category=args.category, limit=args.limit)
        elif args.cmd == "amf":
            payload = project_amf(catalog_path=args.catalog, work_dir=args.work_dir)
        elif args.cmd == "resources":
            payload = project_resources()
        elif args.cmd == "kaggle":
            payload = project_kaggle()
        elif args.cmd == "providers":
            payload = project_providers()
        elif args.cmd == "run-slice":
            payload = run_slice_command(
                args.work_dir,
                rounds=args.rounds,
                seed=args.seed,
                max_evals=args.max_evals,
                slice_kind=args.slice,
            )
        else:
            return 2
        _emit(payload, as_json=as_json)
        return 0
    except AimUltraError as exc:
        err_payload = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
        if as_json:
            print(safe_json_dumps(err_payload, indent=2, sort_keys=True))
        else:
            print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2


__all__ = [
    "main",
    "project_amf",
    "project_failures",
    "project_kaggle",
    "project_ledger",
    "project_providers",
    "project_resources",
    "project_status",
    "run_slice_command",
    "validate_cli_path",
]


if __name__ == "__main__":
    raise SystemExit(main())
