"""Content-addressed ArtifactStore, append-only hash-chained EventLedger, EvidenceBundle, and Replay."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from typing import Any, Mapping

_logger = logging.getLogger(__name__)

import numpy as np

from .contracts import (
    AuthorityRole,
    BackendRecord,
    BrokenChainError,
    CanonicalRecord,
    EvidencePointer,
    GENESIS_HASH,
    ReplayOutcome,
    SCHEMA_VERSION,
    TamperDetectedError,
    WINDOWS_RESERVED_NAMES,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_bytes,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
    validate_safe_relpath,
)

# Backward-compatible aliases re-exported from canonical `contracts.py` and `artifacts.py` (C1 + C4).
from .artifacts import (
    ArtifactStore,
    ReplayCheckResult,
    ReplayManifest,
    _atomic_write_bytes,
    capture_minimal_environment,
    replay_and_verify_bundle,
    verify_evidence_bundle_files,
    write_evidence_bundle,
)

_WINDOWS_RESERVED = WINDOWS_RESERVED_NAMES
_validate_safe_relpath = validate_safe_relpath


def _acquire_file_lock(lock_path: Path, timeout_s: float = 5.0) -> int:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, f"{os.getpid()}:{utc_now_iso()}".encode("utf-8"))
            except Exception:
                os.close(fd)
                lock_path.unlink(missing_ok=True)
                raise
            return fd
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise BrokenChainError(f"Timed out waiting for ledger lock (possible stale lock): {lock_path}")
            time.sleep(0.015)


def _release_file_lock(lock_path: Path, fd: int) -> None:
    try:
        os.close(fd)
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


class AppendOnlyEventLedger:
    """Exclusive-locked append-only JSONL ledger with monotonic seq, hash chain, and external head anchor."""

    def __init__(self, ledger_path: str | Path, *, anchor_path: str | Path | None = None) -> None:
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.anchor_path = Path(anchor_path) if anchor_path is not None else self.ledger_path.with_suffix(".anchor.json")
        self._lock_path = self.ledger_path.with_suffix(".ledger.lock")

    @staticmethod
    def _event_digest(record_without_hash: Mapping[str, Any]) -> str:
        return sha256_canonical(dict(record_without_hash))

    def _read_rows_unlocked(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        raw_lines = self.ledger_path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(raw_lines, start=1):
            if not line.strip():
                continue
            try:
                obj = strict_json_loads(line)
            except Exception as exc:
                raise BrokenChainError(f"Corrupt JSONL line {idx} in ledger: {exc}") from exc
            if not isinstance(obj, dict):
                raise BrokenChainError(f"Ledger line {idx} is not a JSON object")
            rows.append(obj)
        return rows

    def append(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        actor_role: AuthorityRole,
    ) -> dict[str, Any]:
        require_non_empty_str(event_type, "event_type", max_len=128)
        fd = _acquire_file_lock(self._lock_path)
        try:
            rows = self._read_rows_unlocked()
            prev_hash = GENESIS_HASH if not rows else str(rows[-1]["event_sha256"])
            seq = len(rows) + 1
            body = {
                "schema_version": SCHEMA_VERSION,
                "seq": seq,
                "prev_sha256": prev_hash,
                "ts": utc_now_iso(),
                "event_type": event_type,
                "actor_role": actor_role.value,
                "payload": dict(payload),
            }
            event_sha = self._event_digest(body)
            rec = dict(body)
            rec["event_sha256"] = event_sha
            line = strict_canonical_json(rec) + "\n"
            with self.ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            anchor = {
                "schema_version": SCHEMA_VERSION,
                "ledger_seq": seq,
                "head_sha256": event_sha,
                "file_sha256": sha256_file(self.ledger_path),
                "updated_at": utc_now_iso(),
            }
            _atomic_write_bytes(self.anchor_path, (strict_canonical_json(anchor) + "\n").encode("utf-8"))
            return rec
        finally:
            _release_file_lock(self._lock_path, fd)

    def read_all(self) -> list[dict[str, Any]]:
        fd = _acquire_file_lock(self._lock_path)
        try:
            return self._read_rows_unlocked()
        finally:
            _release_file_lock(self._lock_path, fd)

    def _verify_chain_unlocked(self, *, require_anchor: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        rows = self._read_rows_unlocked()
        expected_prev = GENESIS_HASH
        for idx, row in enumerate(rows, start=1):
            seq = row.get("seq")
            if isinstance(seq, bool) or seq != idx:
                raise BrokenChainError(f"Non-monotonic seq at line {idx}: got {seq!r}")
            if row.get("prev_sha256") != expected_prev:
                raise BrokenChainError(f"Chain break at seq {idx}: prev_sha256 mismatch")
            recorded_sha = row.get("event_sha256")
            body = {k: v for k, v in row.items() if k != "event_sha256"}
            recomputed = self._event_digest(body)
            if recorded_sha != recomputed:
                raise BrokenChainError(f"Event tampered at seq {idx}: {recorded_sha} != {recomputed}")
            expected_prev = recomputed

        anchor_ok: bool | None = None
        if self.anchor_path.exists():
            anchor = strict_json_loads(self.anchor_path.read_text(encoding="utf-8"))
            aseq = anchor.get("ledger_seq", -1)
            if isinstance(aseq, bool) or not isinstance(aseq, int):
                raise BrokenChainError(f"Invalid anchor ledger_seq: {aseq!r}")
            head_match = aseq == len(rows) and anchor.get("head_sha256") == (expected_prev if rows else GENESIS_HASH)
            file_match = (not self.ledger_path.exists()) or (anchor.get("file_sha256") == sha256_file(self.ledger_path))
            if not (head_match and file_match):
                raise BrokenChainError("Head anchor sidecar mismatch (possible tail truncation or rewrite)")
            anchor_ok = True
        elif require_anchor and rows:
            raise BrokenChainError("Head anchor sidecar file missing")

        return (
            {
                "valid": True,
                "count": len(rows),
                "head_sha256": expected_prev if rows else GENESIS_HASH,
                "anchor_verified": anchor_ok,
                "anchor_note": "Co-located sidecar detects accidental truncation/edit; not resistant to same-UID attacker rewriting both files.",
            },
            rows,
        )

    def verify_chain(self, *, require_anchor: bool = True) -> dict[str, Any]:
        fd = _acquire_file_lock(self._lock_path)
        try:
            status, _ = self._verify_chain_unlocked(require_anchor=require_anchor)
            return status
        finally:
            _release_file_lock(self._lock_path, fd)

    def recover_partial_tail(self, *, allow_anchor_reset: bool = False) -> dict[str, Any]:
        """Quarantine a truncated/corrupt trailing line after a crash without silently hiding truncation."""
        fd = _acquire_file_lock(self._lock_path)
        try:
            if not self.ledger_path.exists():
                return {"recovered": False, "reason": "no_ledger"}
            raw_bytes = self.ledger_path.read_bytes()
            lines = raw_bytes.splitlines(keepends=True)
            if not lines:
                return {"recovered": False, "reason": "empty"}
            last = lines[-1]
            try:
                parsed_last = strict_json_loads(last.decode("utf-8"))
                if isinstance(parsed_last, dict) and {"seq", "prev_sha256", "event_sha256", "event_type"}.issubset(parsed_last.keys()):
                    return {"recovered": False, "reason": "tail_valid"}
            except Exception as exc:
                _logger.debug("Trailing ledger line failed validation; proceeding to prefix quarantine recovery: %s", exc)
            # Validate prefix hash chain & anchor IN MEMORY BEFORE writing quarantine or replacing ledger_path!
            prefix_bytes = b"".join(lines[:-1])
            prefix_rows: list[dict[str, Any]] = []
            for p_idx, ln in enumerate(prefix_bytes.decode("utf-8", errors="replace").splitlines(), start=1):
                if not ln.strip():
                    continue
                try:
                    p_obj = strict_json_loads(ln)
                except Exception as exc:
                    raise BrokenChainError(f"Prefix line {p_idx} corrupt during recovery: {exc}") from exc
                if not isinstance(p_obj, dict):
                    raise BrokenChainError(f"Prefix line {p_idx} is not an object during recovery")
                prefix_rows.append(p_obj)
            expected_prev = GENESIS_HASH
            for idx, row in enumerate(prefix_rows, start=1):
                rseq = row.get("seq")
                if isinstance(rseq, bool) or rseq != idx or row.get("prev_sha256") != expected_prev:
                    raise BrokenChainError(f"Prefix chain corrupted at seq {idx} during recovery")
                body = {k: v for k, v in row.items() if k != "event_sha256"}
                recomp = self._event_digest(body)
                if row.get("event_sha256") != recomp:
                    raise BrokenChainError(f"Prefix event tampered at seq {idx} during recovery")
                expected_prev = recomp
            head = expected_prev if prefix_rows else GENESIS_HASH

            old_anchor = strict_json_loads(self.anchor_path.read_text(encoding="utf-8")) if self.anchor_path.exists() else None
            if old_anchor is not None and not allow_anchor_reset:
                aseq = old_anchor.get("ledger_seq", -1)
                if isinstance(aseq, bool) or not isinstance(aseq, int) or aseq < 0:
                    raise BrokenChainError(f"Invalid anchor ledger_seq during recovery: {aseq!r}")
                if len(prefix_rows) < aseq:
                    raise BrokenChainError(
                        f"Refusing to reset anchor: prefix has {len(prefix_rows)} rows < anchored seq {aseq} (possible truncation)"
                    )
                if len(prefix_rows) == aseq and old_anchor.get("head_sha256") != head:
                    raise BrokenChainError("Refusing to reset anchor: prefix head_sha256 does not match anchored head")

            tail_sha = sha256_bytes(last)[:12]
            q_name = f"{self.ledger_path.name}.corrupt_tail_{time.time_ns()}_{tail_sha}.bak"
            quarantine = self.ledger_path.with_name(q_name)
            q_fd = os.open(str(quarantine), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(q_fd, "wb") as qfh:
                qfh.write(last)
                qfh.flush()
                os.fsync(qfh.fileno())
            _atomic_write_bytes(self.ledger_path, prefix_bytes)
            anchor = {
                "schema_version": SCHEMA_VERSION,
                "ledger_seq": len(prefix_rows),
                "head_sha256": head,
                "file_sha256": sha256_file(self.ledger_path),
                "updated_at": utc_now_iso(),
                "recovered_from_corrupt_tail": quarantine.name,
            }
            _atomic_write_bytes(self.anchor_path, (strict_canonical_json(anchor) + "\n").encode("utf-8"))
            return {"recovered": True, "quarantine_file": str(quarantine), "retained_rows": len(prefix_rows)}
        finally:
            _release_file_lock(self._lock_path, fd)

    def get_verified_event(self, seq: int, event_sha256: str) -> dict[str, Any] | None:
        """Atomically verify chain and return event row under a single lock (zero TOCTOU)."""
        require_int_not_bool(seq, "seq", min_value=1)
        require_sha256(event_sha256, "event_sha256")
        fd = _acquire_file_lock(self._lock_path)
        try:
            _, rows = self._verify_chain_unlocked(require_anchor=True)
            if seq > len(rows):
                return None
            row = rows[seq - 1]
            return dict(row) if row.get("event_sha256") == event_sha256 else None
        finally:
            _release_file_lock(self._lock_path, fd)

    def contains_event(self, seq: int, event_sha256: str) -> bool:
        """Cross-check membership against verified chain under a single lock (closes AIM V3 RR-10)."""
        return self.get_verified_event(seq, event_sha256) is not None


# ReplayManifest, ReplayCheckResult, capture_minimal_environment, write_evidence_bundle,
# verify_evidence_bundle_files, and replay_and_verify_bundle are canonically owned by
# `artifacts.py` and re-exported at top of module (C4).
