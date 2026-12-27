"""Data, SHA-256 CAS ArtifactRegistry, Dataset Lineage, and ExperimentStore for AMDE V7.5."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import errno
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any, Mapping

from amde_v75.core import SecurityBoundaryError, ValidationError, strict_json_dumps, strict_json_loads, utc_now_iso

MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    version: str
    shape: tuple[int, ...]
    dtype: str
    columns: tuple[str, ...]
    content_sha256: str
    source_uri: str = ""
    parent_dataset_id: str | None = None

    def validate(self) -> None:
        if not self.dataset_id or not self.version:
            raise ValidationError("dataset_id and version required")
        if not _HEX64.match(self.content_sha256):
            raise ValidationError("invalid dataset content_sha256")
        if any(dim < 0 for dim in self.shape):
            raise ValidationError("dataset shape dimensions must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["shape"] = list(self.shape)
        d["columns"] = list(self.columns)
        return d


def _read_regular_bounded(path: Path, max_bytes: int) -> bytes:
    import stat

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ELOOP:
            raise SecurityBoundaryError(f"Symlink rejected: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SecurityBoundaryError(f"Non-regular file rejected: {path}")
        if st.st_size > max_bytes:
            raise SecurityBoundaryError(f"Artifact exceeds {max_bytes} byte cap: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise SecurityBoundaryError(f"Artifact exceeds {max_bytes} byte cap: {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


class ArtifactRegistry:
    """Content-addressed SHA-256 object store with traversal, symlink, and cap enforcement."""

    def __init__(self, root_dir: str | Path, *, max_bytes: int = MAX_ARTIFACT_BYTES) -> None:
        raw_root = Path(root_dir)
        if raw_root.is_symlink():
            raise SecurityBoundaryError(f"CAS root symlink rejected: {raw_root}")
        self.root_dir = raw_root.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    def _safe_path(self, digest: str) -> Path:
        if not isinstance(digest, str) or not _HEX64.match(digest):
            raise SecurityBoundaryError(f"Invalid CAS digest rejected: {digest!r}")
        raw_dir = self.root_dir / digest[:2]
        if raw_dir.is_symlink():
            raise SecurityBoundaryError(f"CAS shard symlink rejected: {raw_dir}")
        raw_path = raw_dir / digest
        if raw_path.is_symlink():
            raise SecurityBoundaryError(f"CAS symlink rejected: {raw_path}")
        p = raw_path.resolve()
        if not p.is_relative_to(self.root_dir):
            raise SecurityBoundaryError(f"CAS path escape rejected: {p}")
        return p

    def put_bytes(self, data: bytes) -> str:
        if len(data) > self.max_bytes:
            raise ValidationError(f"Artifact exceeds {self.max_bytes} byte cap")
        digest = sha256_bytes(data)
        target = self._safe_path(digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            if sha256_bytes(_read_regular_bounded(target, self.max_bytes)) != digest:
                raise SecurityBoundaryError(f"Existing CAS object corrupted: {digest}")
            return digest
        fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".cas_")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return digest

    def get_bytes(self, digest: str) -> bytes:
        target = self._safe_path(digest)
        if not target.is_file():
            raise FileNotFoundError(f"Artifact not found: {digest}")
        raw = _read_regular_bounded(target, self.max_bytes)
        if sha256_bytes(raw) != digest:
            raise SecurityBoundaryError(f"Artifact hash mismatch: {digest}")
        return raw

    def verify_all(self) -> tuple[bool, int, list[str]]:
        checked = 0
        corrupt: list[str] = []
        for sub in sorted(self.root_dir.iterdir()):
            if sub.is_symlink():
                corrupt.append(str(sub))
                continue
            if not sub.is_dir():
                continue
            for fp in sorted(sub.iterdir()):
                if fp.is_symlink() or not fp.is_file():
                    corrupt.append(str(fp))
                    continue
                digest = fp.name
                checked += 1
                try:
                    raw = _read_regular_bounded(fp, self.max_bytes)
                except SecurityBoundaryError:
                    corrupt.append(digest)
                    continue
                if not _HEX64.match(digest) or sha256_bytes(raw) != digest:
                    corrupt.append(digest)
        return (not corrupt), checked, corrupt


class ExperimentStore:
    """SQLite-backed reproducible dataset lineage & experiment registry with backup/restore."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = sqlite3.connect(str(self.db_path), timeout=15.0)
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            with self._conn:
                self._conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS datasets (
                        dataset_id TEXT PRIMARY KEY,
                        version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        parent_dataset_id TEXT,
                        spec_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS experiments (
                        run_id TEXT PRIMARY KEY,
                        dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                        pipeline_kind TEXT NOT NULL,
                        metric_id TEXT NOT NULL,
                        score REAL NOT NULL,
                        seed INTEGER NOT NULL,
                        artifact_sha256 TEXT,
                        record_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "ExperimentStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def register_dataset(self, spec: DatasetSpec) -> None:
        spec.validate()
        assert self._conn is not None
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO datasets(dataset_id, version, content_sha256, parent_dataset_id, spec_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    version=excluded.version,
                    content_sha256=excluded.content_sha256,
                    parent_dataset_id=excluded.parent_dataset_id,
                    spec_json=excluded.spec_json
                """,
                (spec.dataset_id, spec.version, spec.content_sha256, spec.parent_dataset_id, strict_json_dumps(spec.to_dict()), utc_now_iso()),
            )

    def record_experiment(
        self,
        run_id: str,
        dataset_id: str,
        pipeline_kind: str,
        metric_id: str,
        score: float,
        seed: int,
        metadata: Mapping[str, Any],
        *,
        artifact_sha256: str | None = None,
    ) -> None:
        assert self._conn is not None
        payload = {"run_id": run_id, "dataset_id": dataset_id, "pipeline_kind": pipeline_kind, "metric_id": metric_id, "score": float(score), "seed": int(seed), "artifact_sha256": artifact_sha256, "metadata": dict(metadata)}
        encoded = strict_json_dumps(payload)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO experiments(run_id, dataset_id, pipeline_kind, metric_id, score, seed, artifact_sha256, record_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO NOTHING
                """,
                (run_id, dataset_id, pipeline_kind, metric_id, float(score), int(seed), artifact_sha256, encoded, utc_now_iso()),
            )

    def export_jsonl(self, out_path: str | Path) -> str:
        assert self._conn is not None
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        lines = [r["record_json"] for r in self._conn.execute("SELECT record_json FROM experiments ORDER BY run_id ASC").fetchall()]
        raw = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        fd, tmp = tempfile.mkstemp(dir=str(dst.parent), prefix=".exp_")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dst)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return sha256_bytes(raw)

    def backup_to(self, dst_path: str | Path) -> str:
        assert self._conn is not None
        dst = Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        bak = sqlite3.connect(str(dst))
        try:
            self._conn.backup(bak)
            ic = [r[0] for r in bak.execute("PRAGMA integrity_check").fetchall()]
            if ic != ["ok"]:
                raise RuntimeError(f"Backup integrity failed: {ic}")
        finally:
            bak.close()
        digest = hashlib.sha256()
        with dst.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def import_jsonl(store: "ExperimentStore", jsonl_path: str | Path) -> int:
        cnt = 0
        for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = strict_json_loads(line)
            store.record_experiment(
                obj["run_id"], obj["dataset_id"], obj["pipeline_kind"],
                obj["metric_id"], obj["score"], obj["seed"], obj.get("metadata", {}),
                artifact_sha256=obj.get("artifact_sha256"),
            )
            cnt += 1
        return cnt


def load_json_verified(path: str | Path, expected_sha256: str, *, max_bytes: int = MAX_ARTIFACT_BYTES) -> dict[str, Any]:
    p = Path(path)
    if p.is_symlink():
        raise SecurityBoundaryError(f"Symlink rejected: {p}")
    raw = _read_regular_bounded(p, max_bytes)
    actual = sha256_bytes(raw)
    if actual != expected_sha256:
        raise SecurityBoundaryError(f"SHA-256 mismatch for {path}: expected={expected_sha256} actual={actual}")
    parsed = strict_json_loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValidationError(f"Expected JSON object in {path}")
    return parsed
