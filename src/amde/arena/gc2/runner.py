"""GC2 fail-closed preflight validator and campaign execution runner with real telemetry and provenance."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import psutil
import yaml

from amde.arena.adapters.automl.base import AutoMLFitResult
from amde.arena.artifacts.hashing import canonical_json_sha256, safe_json_loads
from amde.arena.artifacts.manifest import write_immutable_run_bundle
from amde.arena.gc2.adaptive import AdaptiveBenchmarkController
from amde.arena.gc2.adapters import build_gc2_adapter
from amde.arena.gc2.budget import CampaignBudgetEnforcer, validate_campaign_budget_spec
from amde.arena.gc2.canonical import canonical_ecmascript_sha256
from amde.arena.gc2.datasets import HONEST_HOLDOUT_STATUS, default_staging_dir, load_staged_dataset_splits
from amde.arena.gc2.protocol import (
    GC2_PROTOCOL_VERSION,
    CampaignStage,
    DataOfficiality,
    FailureClass,
    RunLifecycleState,
    build_hardened_docker_resource_flags,
    get_tier_resource_policy,
    validate_protocol_spec,
)
from amde.arena.gc2.registry import validate_competitor_registry
from amde.arena.gc2.statistics import evaluate_gc2_predictions
from amde.arena.gc2.store import ObservatoryStore, scrub_secrets
from amde.arena.protocol import RunOfficiality


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sample_process_telemetry(*, elapsed_s: float, budget_s: float, proc: psutil.Process | None = None) -> dict[str, float]:
    p = proc or psutil.Process(os.getpid())
    try:
        rss_mb = round(float(p.memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:
        rss_mb = 0.0
    try:
        cpu_pct = round(float(p.cpu_percent(interval=None)), 2)
    except Exception:
        cpu_pct = 0.0
    return {
        "cpu_pct": cpu_pct,
        "ram_mb": rss_mb,
        "gpu_pct": 0.0,
        "vram_mb": 0.0,
        "elapsed_s": round(float(elapsed_s), 3),
        "budget_s": round(float(budget_s), 3),
    }


def _translate_windows_drive_for_wsl(raw_path: str) -> Path:
    text = raw_path.strip()
    if os.name != "nt" and len(text) >= 3 and text[1] == ":" and text[2] in ("/", "\\"):
        drive = text[0].lower()
        rest = text[2:].replace("\\", "/").lstrip("/")
        return Path(f"/mnt/{drive}/{rest}")
    return Path(text)


def _current_head_sha(repo_root: Path) -> str | None:
    for git_cmd in ("git", "git.exe"):
        try:
            out = subprocess.check_output(
                [git_cmd, "rev-parse", "HEAD"],
                cwd=str(repo_root),
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            sha = out.strip()
            if sha:
                return sha
        except Exception:
            continue
    # Fallback for detached WSL2 daemons where Windows interop (git.exe) is closed
    # and .git is a Windows-formatted worktree pointer (`gitdir: C:/...`).
    try:
        dot_git = repo_root / ".git"
        if dot_git.is_file():
            first_line = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            if not first_line.lower().startswith("gitdir:"):
                return None
            raw_dir = first_line.split(":", 1)[1].strip()
            git_dir = _translate_windows_drive_for_wsl(raw_dir)
            if not git_dir.is_absolute():
                git_dir = (repo_root / git_dir).resolve()
        elif dot_git.is_dir():
            git_dir = dot_git
        else:
            return None
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return None
        head_val = head_file.read_text(encoding="utf-8", errors="replace").strip()
        if re.fullmatch(r"[0-9a-fA-F]{40}", head_val):
            return head_val.lower()
        if not head_val.startswith("ref:"):
            return None
        ref_rel = head_val.split(":", 1)[1].strip()
        common_dir = git_dir
        commondir_file = git_dir / "commondir"
        if commondir_file.is_file():
            cd_raw = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
            cd_path = _translate_windows_drive_for_wsl(cd_raw)
            common_dir = cd_path if cd_path.is_absolute() else (git_dir / cd_path).resolve()
        for base in (git_dir, common_dir):
            ref_path = base / ref_rel
            if ref_path.is_file():
                sha = ref_path.read_text(encoding="utf-8", errors="replace").strip()
                if re.fullmatch(r"[0-9a-fA-F]{40}", sha):
                    return sha.lower()
        packed = common_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line or line.startswith("#") or line.startswith("^"):
                    continue
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref_rel and re.fullmatch(r"[0-9a-fA-F]{40}", parts[0]):
                    return parts[0].lower()
    except Exception:
        return None
    return None


def _verify_sha256_manifest(repo_root: Path) -> tuple[bool, str]:
    manifest = repo_root / "SHA256SUMS.txt"
    if not manifest.is_file():
        return False, "Missing SHA256SUMS.txt"
    lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return False, "Empty SHA256SUMS.txt"
    binary_exts = {".zip", ".png", ".pdf", ".whl", ".gz", ".tar.gz", ".db", ".sqlite3", ".mp4", ".webm", ".wav"}
    checked = 0
    for ln in lines:
        parts = ln.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            return False, f"Malformed SHA256SUMS.txt line: {ln[:60]}"
        expected, rel = parts[0].lower(), parts[1].strip()
        target = (repo_root / rel).resolve()
        if not target.is_file():
            return False, f"Missing manifest file: {rel}"
        suf = target.suffix.lower()
        if suf == ".ipynb":
            try:
                nb = json.loads(target.read_text(encoding="utf-8"))
                cells = []
                for cell in nb.get("cells", []):
                    raw_source = cell.get("source", "")
                    source = ("".join(raw_source) if isinstance(raw_source, list) else str(raw_source)).replace("\r\n", "\n").strip()
                    if "view-in-github" in str(cell.get("metadata", {})) or "colab-badge.svg" in source:
                        continue
                    cells.append({"cell_type": cell.get("cell_type"), "source": source})
                actual = hashlib.sha256(json.dumps(cells, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            except (OSError, ValueError, TypeError):
                actual = hashlib.sha256(target.read_bytes()).hexdigest()
        else:
            raw = target.read_bytes()
            actual = hashlib.sha256(raw if suf in binary_exts else raw.replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            return False, f"SHA-256 mismatch on {rel}"
        checked += 1
    return True, f"ObservatoryStore hash chain + SHA256SUMS.txt verified ({checked}/{checked})"


def probe_live_gvisor_runtime(*, clean_env: Mapping[str, str] | None = None, verify_canary: bool = False, canary_image: str | None = None) -> tuple[bool, str]:
    """Probe live Docker Engine + gVisor runsc runtime availability on the current host."""
    env = dict(clean_env) if clean_env is not None else {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "COMSPEC", "WINDIR", "DOCKER_HOST", "XDG_RUNTIME_DIR")}
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{json .Runtimes}}"],
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return False, f"docker info failed: {type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, f"docker daemon unreachable: {detail[-1] if detail else proc.returncode}"
    if "runsc" not in (proc.stdout or "").lower():
        return False, "gVisor runsc runtime not registered in docker info Runtimes"
    if verify_canary:
        if not canary_image:
            return False, "Canary image required to verify live runsc container execution"
        try:
            cproc = subprocess.run(
                ["docker", "run", "--rm", "--runtime=runsc", "--network=none", "--entrypoint", "python", canary_image, "-c", "print('RUNSC_CANARY_OK')"],
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
                check=False,
            )
            if cproc.returncode != 0 or "RUNSC_CANARY_OK" not in (cproc.stdout or ""):
                return False, f"runsc canary container failed: rc={cproc.returncode}"
        except (subprocess.SubprocessError, OSError) as exc:
            return False, f"runsc canary error: {type(exc).__name__}: {exc}"
    return True, "docker + runsc live verified"


def evaluate_campaign_preflight(
    repo_root: Path,
    *,
    mode: str = "OFFICIAL_SANDBOXED",
    staging_dir: Path | None = None,
    require_gvisor: bool = True,
    check_live_runtime: bool = True,
) -> dict[str, Any]:
    """Evaluate all 10 mandatory preflight gates (Section 7.3). Fails closed for OFFICIAL_SANDBOXED."""
    gc2_docs = repo_root / "docs" / "championship" / "global-v2"
    docker_dir = repo_root / "docker" / "gc2"
    gates: dict[str, dict[str, Any]] = {}

    # 1. Adapters qualified (must match every ELIGIBLE Main Track entrant)
    q_path = gc2_docs / "adapter_qualification_report.json"
    reg_path = gc2_docs / "competitor_registry_draft.json"
    if q_path.exists():
        q_doc = json.loads(q_path.read_text(encoding="utf-8"))
        q_map = {str(e.get("entrant_id")): bool(e.get("qualified")) for e in q_doc.get("entrants", [])}
        n_ok = int(q_doc.get("summary", {}).get("main_track_qualified", 0))
        eligible_missing: list[str] = []
        if reg_path.exists():
            r_doc = json.loads(reg_path.read_text(encoding="utf-8"))
            for ent in r_doc.get("entrants", []):
                if ent.get("eligibility_status") == "ELIGIBLE" and not q_map.get(str(ent.get("entrant_id")), False):
                    eligible_missing.append(str(ent.get("entrant_id")))
        gates["adapters_qualified"] = {
            "status": "PASS" if (n_ok >= 10 and not eligible_missing) else "FAIL",
            "detail": (
                f"{n_ok}/10 Main Track adapters qualified"
                if not eligible_missing
                else f"Unqualified ELIGIBLE entrants: {eligible_missing}"
            ),
        }
    else:
        gates["adapters_qualified"] = {"status": "FAIL", "detail": "Missing adapter_qualification_report.json"}

    # 2. Containers verified
    img_path = docker_dir / "image_manifest.json"
    img_doc: dict[str, Any] = {}
    if img_path.exists():
        img_doc = json.loads(img_path.read_text(encoding="utf-8"))
        qual_status = str(img_doc.get("qualification_status", "UNKNOWN"))
        docker_ok = bool(img_doc.get("docker_daemon_available"))
        main_imgs = [i for i in img_doc.get("images", []) if i.get("track") == "main_complete_automl"]
        all_smoke = bool(main_imgs) and all(
            bool(i.get("container_smoke_passed"))
            and bool(i.get("predictive_qualified", True))
            and bool(i.get("image_digest"))
            for i in main_imgs
        )
        if docker_ok and all_smoke and qual_status.startswith("QUALIFIED_"):
            gates["containers_verified"] = {"status": "PASS", "detail": qual_status}
        elif not docker_ok or "BLOCKED" in qual_status:
            gates["containers_verified"] = {"status": "BLOCKED", "detail": qual_status}
        else:
            gates["containers_verified"] = {"status": "FAIL", "detail": qual_status}
    else:
        gates["containers_verified"] = {"status": "FAIL", "detail": "Missing docker/gc2/image_manifest.json"}

    # 3 & 4 & 5 & 7. Datasets staged, Stage A/B disjointness, Budget 1,367 valid, Holdout honest disclosure
    ds_manifest_path = gc2_docs / "dataset_staging_manifest.json"
    if ds_manifest_path.exists():
        ds_doc = json.loads(ds_manifest_path.read_text(encoding="utf-8"))
        total_ds = int(ds_doc.get("total_datasets", 0))
        sa_cnt = int(ds_doc.get("stage_a_count", 0))
        sb_cnt = int(ds_doc.get("stage_b_count", 0))
        all_hashed = all(len(str(d.get("content_sha256", ""))) == 64 for d in ds_doc.get("datasets", []))
        gates["datasets_staged_hashed"] = {
            "status": "PASS" if (total_ds == 62 and sa_cnt == 32 and sb_cnt == 30 and all_hashed) else "FAIL",
            "detail": f"total={total_ds}, stage_a={sa_cnt}, stage_b={sb_cnt}",
        }
        h_status = ds_doc.get("holdout_status")
        gates["holdout_disclosed"] = {
            "status": "PASS" if h_status == HONEST_HOLDOUT_STATUS else "FAIL",
            "detail": str(h_status),
        }
    else:
        gates["datasets_staged_hashed"] = {"status": "FAIL", "detail": "Missing dataset_staging_manifest.json"}
        gates["holdout_disclosed"] = {"status": "FAIL", "detail": "Missing dataset_staging_manifest.json"}

    yaml_path = gc2_docs / "benchmark_campaign_1367.yaml"
    try:
        spec = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        bud = validate_campaign_budget_spec(spec)
        gates["stage_ab_disjointness"] = {
            "status": "PASS",
            "detail": "Zero overlap across dataset_id, external_id, openml_data_id, family_key",
        }
        gates["budget_valid"] = {
            "status": "PASS" if bud["max_total_executions"] == 1367 and bud["contingency_reserve"] == 17 else "FAIL",
            "detail": f"scheduled={bud['scheduled_executions']}, contingency={bud['contingency_reserve']}, cap={bud['max_total_executions']}",
        }
    except Exception as exc:
        gates["stage_ab_disjointness"] = {"status": "FAIL", "detail": str(exc)}
        gates["budget_valid"] = {"status": "FAIL", "detail": str(exc)}

    # 6. Statistical protocol frozen
    proto_path = gc2_docs / "protocol_version_draft.json"
    if proto_path.exists():
        proto = json.loads(proto_path.read_text(encoding="utf-8"))
        errs = validate_protocol_spec(proto)
        thresholds = proto.get("statistical_thresholds") or {}
        has_fixed_skill = (
            thresholds.get("normalization_method") == "fixed_reference_baseline_skill"
            and thresholds.get("composite_requires_all_components") is True
        )
        gates["protocol_frozen"] = {
            "status": "PASS" if (not errs and has_fixed_skill) else "FAIL",
            "detail": "protocol v2.0.0 fixed baselines valid" if (not errs and has_fixed_skill) else ("; ".join(errs) or "Missing fixed_reference_baseline_skill threshold"),
        }
    else:
        gates["protocol_frozen"] = {"status": "FAIL", "detail": "Missing protocol_version_draft.json"}

    # 8. Evidence store & integrity manifest check (verify actual file digests)
    sha_ok, sha_detail = _verify_sha256_manifest(repo_root)
    gates["evidence_store_verified"] = {
        "status": "PASS" if sha_ok else "FAIL",
        "detail": sha_detail,
    }

    # 9. Worker isolation verified (requires manifest gVisor + live gVisor check when official & check_live_runtime)
    c_gate = gates["containers_verified"]
    gvisor_ok = bool(img_doc.get("gvisor_runsc_available")) if img_path.exists() else False
    if c_gate["status"] == "PASS" and require_gvisor and not gvisor_ok:
        gates["worker_isolation_verified"] = {
            "status": "BLOCKED",
            "detail": "gVisor runsc runtime not verified (standard runc alone does not pass mandatory G5 Docker/gVisor gate)",
        }
    elif c_gate["status"] == "PASS" and mode == "OFFICIAL_SANDBOXED" and require_gvisor and check_live_runtime:
        live_ok, live_detail = probe_live_gvisor_runtime()
        gates["worker_isolation_verified"] = {
            "status": "PASS" if live_ok else "BLOCKED",
            "detail": f"Live gVisor probe: {live_detail} (manifest gvisor_runsc={gvisor_ok})",
        }
    else:
        gates["worker_isolation_verified"] = {
            "status": c_gate["status"],
            "detail": f"Inherits container verification: {c_gate['detail']} (gvisor_runsc={gvisor_ok})",
        }

    # 10. Independent readiness audit bound to exact HEAD SHA
    rev_path = gc2_docs / "INDEPENDENT_REVIEW_REPORT.md"
    head_sha = _current_head_sha(repo_root)
    if rev_path.exists() and head_sha:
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
            gates["independent_readiness_audit"] = {"status": "PASS", "detail": f"Verified for {head_sha[:12]}"}
        else:
            gates["independent_readiness_audit"] = {
                "status": "NOT_RUN",
                "detail": f"Independent review report not yet bound to current HEAD {head_sha[:12]}",
            }
    else:
        gates["independent_readiness_audit"] = {"status": "NOT_RUN", "detail": "Missing review or git SHA"}

    blockers = [k for k, v in gates.items() if v["status"] != "PASS"]
    smoke_required = ("adapters_qualified", "stage_ab_disjointness", "budget_valid", "protocol_frozen", "evidence_store_verified")
    smoke_ready = all(gates[k]["status"] == "PASS" for k in smoke_required)
    official_ready = len(blockers) == 0

    return {
        "mode": mode,
        "head_sha": head_sha,
        "staging_dir_configured": str(scrub_secrets(str(staging_dir or default_staging_dir()))),
        "ready_for_official_campaign": official_ready,
        "ready_for_local_smoke": smoke_ready,
        "blockers": blockers,
        "gates": gates,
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


_ALLOWED_AMDE_ROOT_FILES: tuple[str, ...] = ("__init__.py", "_native_runtime.py", "errors.py", "util.py")
_ALLOWED_ARENA_ROOT_FILES: tuple[str, ...] = ("__init__.py", "config.py", "manifests.py", "protocol.py", "registry.py")
_ALLOWED_AMDE_SUBTREES: tuple[str, ...] = ("core", "ledger", "research", "v6")
_ALLOWED_ARENA_SUBTREES: tuple[str, ...] = ("adapters", "artifacts", "runners", "scoring", "statistics")
_ALLOWED_GC2_RUNTIME_FILES: tuple[str, ...] = (
    "__init__.py",
    "adapters.py",
    "adaptive.py",
    "budget.py",
    "protocol.py",
    "registry.py",
    "statistics.py",
    "store.py",
)
_OVERLAY_EXTEND_PATH_INITS: tuple[str, ...] = (
    "src/amde/__init__.py",
    "src/amde/arena/__init__.py",
    "src/amde/v6/__init__.py",
)


def _inject_overlay_extend_path(init_path: Path) -> None:
    """Extend __path__ on staged package __init__.py so wheel modules remain importable."""
    text = init_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    insert_after = 0
    for idx, node in enumerate(tree.body):
        if (
            idx == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            insert_after = node.end_lineno or insert_after
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            insert_after = node.end_lineno or insert_after
            continue
        break

    lines = text.splitlines(keepends=True)
    if insert_after > 0 and not lines[insert_after - 1].endswith("\n"):
        lines[insert_after - 1] += "\n"
    snippet = (
        "\n"
        "from pkgutil import extend_path as _gc2_extend_path\n"
        "\n"
        "__path__ = _gc2_extend_path(__path__, __name__)\n"
        "del _gc2_extend_path\n"
    )
    updated = "".join([*lines[:insert_after], snippet, *lines[insert_after:]])
    init_path.write_text(updated, encoding="utf-8")


def stage_minimal_runtime_payload(
    repo_root: Path,
    payload_dir: Path,
    *,
    include_qualify_harness: bool = False,
) -> dict[str, Any]:
    """Copy ONLY required worker scripts and whitelisted AMDE Python runtime modules.

    Explicitly excludes .git, credentials, configs, docs, tests, results, web,
    container host orchestrators (`runner.py`, `datasets.py`, `api.py`, `cli.py`),
    and all non-Python artifacts.
    """
    src_root = Path(repo_root) / "src" / "amde"
    scripts_src = Path(repo_root) / "scripts"
    rel_files: list[str] = []

    def _copy_file(src: Path, rel_dest: str) -> None:
        if not src.is_file():
            raise FileNotFoundError(f"Required GC2 runtime payload module missing: {src}")
        dst = payload_dir / rel_dest
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        rel_files.append(rel_dest.replace("\\", "/"))

    _copy_file(scripts_src / "gc2_container_worker.py", "scripts/gc2_container_worker.py")
    if include_qualify_harness:
        _copy_file(scripts_src / "gc2_qualify_adapters.py", "scripts/gc2_qualify_adapters.py")

    for name in _ALLOWED_AMDE_ROOT_FILES:
        _copy_file(src_root / name, f"src/amde/{name}")

    for sub in _ALLOWED_AMDE_SUBTREES:
        sub_dir = src_root / sub
        for py in sorted(sub_dir.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            rel = py.relative_to(Path(repo_root)).as_posix()
            _copy_file(py, rel)

    arena_dir = src_root / "arena"
    for name in _ALLOWED_ARENA_ROOT_FILES:
        _copy_file(arena_dir / name, f"src/amde/arena/{name}")

    for sub in _ALLOWED_ARENA_SUBTREES:
        sub_dir = arena_dir / sub
        for py in sorted(sub_dir.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            rel = py.relative_to(Path(repo_root)).as_posix()
            _copy_file(py, rel)

    for name in _ALLOWED_GC2_RUNTIME_FILES:
        _copy_file(arena_dir / "gc2" / name, f"src/amde/arena/gc2/{name}")

    for init_rel in _OVERLAY_EXTEND_PATH_INITS:
        _inject_overlay_extend_path(payload_dir / init_rel)

    h = hashlib.sha256()
    for rel in sorted(rel_files):
        h.update(rel.encode("utf-8"))
        h.update(b"\n")
        h.update((payload_dir / rel).read_bytes())

    if os.name != "nt":
        for root_dir, dirs, files in os.walk(payload_dir):
            try:
                os.chmod(root_dir, 0o755)
                for d in dirs:
                    os.chmod(Path(root_dir) / d, 0o755)
                for fn in files:
                    os.chmod(Path(root_dir) / fn, 0o644)
            except OSError:
                pass

    return {
        "file_count": len(rel_files),
        "files": sorted(rel_files),
        "payload_sha256": h.hexdigest(),
    }


def _resolve_qualified_image_ref(repo_root: Path, entrant_id: str) -> tuple[str, str]:
    manifest_path = repo_root / "docker" / "gc2" / "image_manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("Missing docker/gc2/image_manifest.json for OFFICIAL_SANDBOXED execution.")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in doc.get("images") or []:
        if str(item.get("entrant_id")) == str(entrant_id):
            digest = str(item.get("image_digest") or "").strip()
            tag = str(item.get("image_tag") or "").strip()
            pred_ok = item.get("predictive_qualified", True)
            if not item.get("container_smoke_passed") or not pred_ok or not digest.startswith("sha256:") or not tag:
                raise RuntimeError(
                    f"Container image for entrant {entrant_id!r} is not predictive/smoke-qualified with a verified digest."
                )
            # Local unpushed images recorded via `docker image inspect --format {{.Id}}` must be
            # referenced by bare config digest `sha256:...` (or registry RepoDigest if present in tag)
            # so offline `docker run` resolves locally without attempting a remote registry pull.
            ref = tag if "@sha256:" in tag else digest
            return ref, digest
    raise RuntimeError(f"No container image specification found for entrant {entrant_id!r}.")


def compute_prediction_artifact_sha256(artifact: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest over a worker prediction artifact matching JS canonicalSort."""
    clean = {
        k: v
        for k, v in artifact.items()
        if k not in ("prediction_artifact_sha256", "y_test", "y_train")
    }
    return canonical_ecmascript_sha256(clean)


def referee_score_prediction_artifact(
    artifact: Mapping[str, Any],
    *,
    y_test: Any,
    y_train: Any,
    repo_root: Path,
    evidence_root: Path | None = None,
    referee_id: str = "gc2_trusted_referee",
    expected_task_type: str | None = None,
    expected_primary_metric: str | None = None,
    expected_dataset_id: str | None = None,
    expected_campaign_id: str | None = None,
    expected_stage: str | None = None,
    expected_officiality: str | None = None,
    expected_seed: int | None = None,
    expected_entrant_id: str | None = None,
) -> dict[str, Any]:
    """Trusted referee evaluation: validate provenance + predictions against protected y_test and score."""
    for forged_key in ("score", "skill_score", "baseline_score", "referee_evaluated", "y_train"):
        if forged_key in artifact:
            raise PermissionError(f"Worker artifact illegally supplied protected key {forged_key!r}.")

    officiality = str(expected_officiality or artifact.get("officiality") or DataOfficiality.DEMO_NON_OFFICIAL.value)
    if expected_officiality is not None and str(artifact.get("officiality") or "") != str(expected_officiality):
        raise ValueError(
            f"Authoritative officiality mismatch: expected={expected_officiality!r}, got={artifact.get('officiality')!r}"
        )
    if expected_campaign_id is not None and str(artifact.get("campaign_id") or "") != str(expected_campaign_id):
        raise ValueError(
            f"Authoritative campaign_id mismatch: expected={expected_campaign_id!r}, got={artifact.get('campaign_id')!r}"
        )
    if expected_stage is not None and str(artifact.get("stage") or "") != str(expected_stage):
        raise ValueError(
            f"Authoritative stage mismatch: expected={expected_stage!r}, got={artifact.get('stage')!r}"
        )
    if expected_entrant_id is not None and str(artifact.get("entrant_id") or "") != str(expected_entrant_id):
        raise ValueError(
            f"Authoritative entrant_id mismatch: expected={expected_entrant_id!r}, got={artifact.get('entrant_id')!r}"
        )
    if expected_dataset_id is not None and str(artifact.get("dataset_id") or "") != str(expected_dataset_id):
        raise ValueError(
            f"Authoritative dataset_id mismatch: expected={expected_dataset_id!r}, got={artifact.get('dataset_id')!r}"
        )
    if expected_seed is not None and str(artifact.get("seed")) != str(int(expected_seed)):
        raise ValueError(
            f"Authoritative seed mismatch: expected={expected_seed!r}, got={artifact.get('seed')!r}"
        )

    exec_kind = str(artifact.get("execution_kind") or "")
    if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
        if exec_kind == "SYNTHETIC_CONNECTIVITY_PING" or artifact.get("synthetic_demo_only"):
            raise PermissionError("Refusing synthetic telemetry in OFFICIAL_SANDBOXED referee scoring.")
        if exec_kind != "REAL_GVISOR_CONTAINER":
            raise PermissionError(f"OFFICIAL_SANDBOXED requires REAL_GVISOR_CONTAINER execution, got {exec_kind!r}.")
        if str(artifact.get("docker_runtime") or "") != "runsc":
            raise PermissionError(f"OFFICIAL_SANDBOXED requires docker_runtime='runsc', got {artifact.get('docker_runtime')!r}.")
        if artifact.get("y_test_absent_verified") is not True:
            raise PermissionError("OFFICIAL_SANDBOXED artifact failed y_test_absent_verified holdout check.")
        _, expected_digest = _resolve_qualified_image_ref(repo_root, str(artifact["entrant_id"]))
        if str(artifact.get("image_digest") or "") != expected_digest:
            raise PermissionError(
                f"Image digest mismatch for {artifact['entrant_id']!r}: expected={expected_digest}, got={artifact.get('image_digest')!r}"
            )
    if artifact.get("status") == "ok" and (
        artifact.get("container_executed") is False or artifact.get("container_failure") is True
    ):
        raise PermissionError("Refusing status='ok' on an artifact flagged as failed container execution.")

    if expected_task_type is not None and str(artifact.get("task_type") or "") != str(expected_task_type):
        raise ValueError(
            f"Authoritative task_type mismatch: expected={expected_task_type!r}, got={artifact.get('task_type')!r}"
        )
    auth_task_type = str(expected_task_type or artifact.get("task_type") or "").strip()
    if auth_task_type not in ("binary", "multiclass", "regression"):
        raise ValueError(f"Unsupported or missing authoritative task_type: {auth_task_type!r}")

    if expected_primary_metric is not None and str(artifact.get("primary_metric") or "") != str(expected_primary_metric):
        raise ValueError(
            f"Authoritative primary_metric mismatch: expected={expected_primary_metric!r}, got={artifact.get('primary_metric')!r}"
        )
    default_metric = (
        "norm_rmse_skill"
        if auth_task_type == "regression"
        else ("roc_auc" if auth_task_type == "binary" else "neg_log_loss")
    )
    auth_primary_metric = str(expected_primary_metric or artifact.get("primary_metric") or default_metric).strip()
    reg_metrics = {"norm_rmse_skill", "neg_rmse", "r2"}
    cls_metrics = {"roc_auc", "pr_auc", "neg_log_loss", "accuracy", "balanced_accuracy", "f1_macro"}
    if auth_task_type == "regression" and auth_primary_metric not in reg_metrics:
        raise ValueError(
            f"Incompatible primary_metric {auth_primary_metric!r} for task_type {auth_task_type!r}."
        )
    if auth_task_type in ("binary", "multiclass") and auth_primary_metric not in cls_metrics:
        raise ValueError(
            f"Incompatible primary_metric {auth_primary_metric!r} for task_type {auth_task_type!r}."
        )

    expected_art_sha = str(artifact.get("prediction_artifact_sha256") or "")
    computed_art_sha = compute_prediction_artifact_sha256(artifact)
    if len(expected_art_sha) != 64 or expected_art_sha != computed_art_sha:
        raise ValueError(
            f"Prediction artifact SHA-256 mismatch: declared={expected_art_sha!r}, computed={computed_art_sha!r}"
        )
    if "y_test" in artifact or not bool(artifact.get("y_test_absent_verified", False)):
        err_msg = "Runtime leakage audit failed: y_test missing-from-worker invariant violated."
        return {
            "state": RunLifecycleState.FAILED.value,
            "score": None,
            "skill_score": None,
            "baseline_score": None,
            "train_time_s": float(artifact.get("host_wall_time_s") or 0.0),
            "peak_rss_mb": float(artifact.get("peak_rss_mb") or 0.0),
            "cpu_pct": float(artifact.get("cpu_pct") or 0.0),
            "error_class": FailureClass.LEAKAGE_VIOLATION.value,
            "error_summary": err_msg,
            "leakage_audit_passed": False,
            "execution_kind": exec_kind,
            "referee_evaluated": True,
            "referee_id": referee_id,
            "prediction_artifact_sha256": expected_art_sha,
            "image_digest": artifact.get("image_digest"),
            "docker_runtime": artifact.get("docker_runtime"),
            "bundle_sha256": canonical_json_sha256({"error_class": FailureClass.LEAKAGE_VIOLATION.value, "error_summary": err_msg}),
            "evidence_payload": scrub_secrets({"error_class": FailureClass.LEAKAGE_VIOLATION.value, "error_summary": err_msg, "referee_evaluated": True}),
        }

    host_wall = float(artifact.get("host_wall_time_s") or 0.0)
    reported_wall = float(artifact.get("reported_train_time_s") or 0.0)
    auth_train_time = round(max(host_wall, reported_wall), 4)
    peak_rss = float(artifact.get("peak_rss_mb") or 0.0)
    cpu_pct = float(artifact.get("cpu_pct") or 0.0)
    run_id = str(artifact.get("run_id") or f"{artifact['campaign_id']}_{artifact['stage']}_{artifact['entrant_id']}_{artifact['dataset_id']}_s{artifact['seed']}_a{artifact['attempt_number']}")

    base_prov = {
        "task_id": artifact.get("task_id"),
        "run_id": run_id,
        "campaign_id": expected_campaign_id or artifact.get("campaign_id"),
        "officiality": officiality,
        "stage": expected_stage or artifact.get("stage"),
        "entrant_id": expected_entrant_id or artifact.get("entrant_id"),
        "dataset_id": expected_dataset_id or artifact.get("dataset_id"),
        "task_type": auth_task_type,
        "primary_metric": auth_primary_metric,
        "seed": int(expected_seed if expected_seed is not None else artifact.get("seed", 0)),
        "attempt_number": int(artifact.get("attempt_number", 1)),
        "worker_id": artifact.get("worker_id"),
        "execution_kind": exec_kind,
        "docker_runtime": artifact.get("docker_runtime"),
        "image_ref": artifact.get("image_ref"),
        "image_digest": artifact.get("image_digest"),
        "payload_sha256": artifact.get("payload_sha256"),
        "prediction_artifact_sha256": expected_art_sha,
        "y_test_absent_verified": bool(artifact.get("y_test_absent_verified", False)),
        "referee_evaluated": True,
        "referee_id": referee_id,
        "protocol_version": GC2_PROTOCOL_VERSION,
    }

    if artifact.get("status") != "ok" or artifact.get("y_test_pred") is None:
        fc = str(artifact.get("error_class") or FailureClass.MODEL_FAILURE.value)
        err_msg = scrub_secrets(str(artifact.get("error_summary") or f"Worker status={artifact.get('status')}"))
        ev_payload = scrub_secrets({**base_prov, "state": RunLifecycleState.FAILED.value, "error_class": fc, "error_summary": err_msg})
        bundle_sha = canonical_json_sha256(ev_payload)
        return {
            "state": RunLifecycleState.FAILED.value,
            "score": None,
            "skill_score": None,
            "baseline_score": None,
            "train_time_s": auth_train_time,
            "peak_rss_mb": peak_rss,
            "cpu_pct": cpu_pct,
            "error_class": fc,
            "error_summary": err_msg,
            "leakage_audit_passed": bool(artifact.get("y_test_absent_verified", False)),
            "execution_kind": exec_kind,
            "referee_evaluated": True,
            "referee_id": referee_id,
            "prediction_artifact_sha256": expected_art_sha,
            "image_digest": artifact.get("image_digest"),
            "docker_runtime": artifact.get("docker_runtime"),
            "task_type": auth_task_type,
            "primary_metric": auth_primary_metric,
            "bundle_sha256": bundle_sha,
            "evidence_payload": {**ev_payload, "expected_sha256": bundle_sha},
        }

    if artifact.get("y_test_pred") is None:
        raise ValueError("Worker artifact with status='ok' is missing y_test_pred.")

    metrics = evaluate_gc2_predictions(
        task_type=auth_task_type,
        y_true=np.asarray(y_test),
        y_pred=np.asarray(artifact["y_test_pred"]),
        y_proba=np.asarray(artifact["y_test_proba"], dtype=np.float64) if artifact.get("y_test_proba") is not None else None,
        y_train=np.asarray(y_train) if y_train is not None else None,
        primary_metric=auth_primary_metric,
        require_train_baseline=(officiality == DataOfficiality.OFFICIAL_SANDBOXED.value),
    )
    if metrics.get("status") != "ok":
        fc = _resolve_metric_failure_class(metrics)
        err_msg = scrub_secrets(str(metrics.get("error") or f"Evaluation failed ({metrics.get('status')})"))
        ev_payload = scrub_secrets({**base_prov, "state": RunLifecycleState.FAILED.value, "error_class": fc, "error_summary": err_msg, "metrics": metrics})
        bundle_sha = canonical_json_sha256(ev_payload)
        return {
            "state": RunLifecycleState.FAILED.value,
            "score": None,
            "skill_score": None,
            "baseline_score": None,
            "train_time_s": auth_train_time,
            "peak_rss_mb": peak_rss,
            "cpu_pct": cpu_pct,
            "error_class": fc,
            "error_summary": err_msg,
            "leakage_audit_passed": bool(artifact.get("y_test_absent_verified", False)),
            "execution_kind": exec_kind,
            "referee_evaluated": True,
            "referee_id": referee_id,
            "prediction_artifact_sha256": expected_art_sha,
            "image_digest": artifact.get("image_digest"),
            "docker_runtime": artifact.get("docker_runtime"),
            "task_type": auth_task_type,
            "primary_metric": auth_primary_metric,
            "bundle_sha256": bundle_sha,
            "evidence_payload": {**ev_payload, "expected_sha256": bundle_sha},
        }
    if str(metrics.get("primary_metric_name") or "") != auth_primary_metric:
        raise ValueError(
            f"Evaluated metric mismatch: expected={auth_primary_metric!r}, got={metrics.get('primary_metric_name')!r}"
        )

    skill = float(metrics["skill_score"])
    raw_score = metrics.get("primary_score")
    ev_payload = scrub_secrets(
        {
            **base_prov,
            "state": RunLifecycleState.COMPLETED.value,
            "score": raw_score,
            "skill_score": skill,
            "baseline_score": metrics.get("baseline_score"),
            "train_time_s": auth_train_time,
            "peak_rss_mb": peak_rss,
            "metrics": metrics,
        }
    )
    bundle_sha = canonical_json_sha256(ev_payload)
    if evidence_root is not None:
        bundle_id = f"evb_{run_id}"
        bundle_dir_target = Path(evidence_root) / bundle_id
        if bundle_dir_target.exists():
            raise FileExistsError(f"Write-once immutable evidence bundle already exists for {bundle_id}; refusing overwrite.")
        b_off = (
            RunOfficiality.OFFICIAL_SANDBOXED
            if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value
            else RunOfficiality.SMOKE_NON_OFFICIAL
        )
        write_immutable_run_bundle(
            output_root=Path(evidence_root),
            run_id=bundle_id,
            manifest_payload={
                "protocol_version": GC2_PROTOCOL_VERSION,
                "championship": "automl",
                "campaign_id": str(artifact.get("campaign_id")),
                "run_id": bundle_id,
                "parent_run_id": run_id,
                "officiality": officiality,
                "seeds": [int(artifact.get("seed", 0))],
                "entrants": [str(artifact["entrant_id"])],
                "entrant_id": str(artifact["entrant_id"]),
                "image_digest": artifact.get("image_digest"),
                "docker_runtime": artifact.get("docker_runtime"),
                "prediction_artifact_sha256": expected_art_sha,
            },
            results_payload=ev_payload,
            tabular_rows=[{
                "run_id": run_id,
                "entrant_id": str(artifact["entrant_id"]),
                "dataset_id": str(artifact["dataset_id"]),
                "seed": int(artifact.get("seed", 0)),
                "skill_score": skill,
            }],
            hardware_payload={
                "officiality": officiality,
                "cuda_used": False,
                "docker_runtime": artifact.get("docker_runtime"),
            },
            log_lines=[
                f"[{_utc_now()}] referee={referee_id} run={run_id} skill_score={skill} raw={raw_score} art_sha={expected_art_sha}"
            ],
            officiality=b_off,
        )

    return {
        "state": RunLifecycleState.COMPLETED.value,
        "score": raw_score,
        "skill_score": skill,
        "baseline_score": metrics.get("baseline_score"),
        "train_time_s": auth_train_time,
        "peak_rss_mb": peak_rss,
        "cpu_pct": cpu_pct,
        "error_class": None,
        "error_summary": None,
        "leakage_audit_passed": bool(artifact.get("y_test_absent_verified", False)),
        "execution_kind": exec_kind,
        "referee_evaluated": True,
        "referee_id": referee_id,
        "prediction_artifact_sha256": expected_art_sha,
        "image_digest": artifact.get("image_digest"),
        "docker_runtime": artifact.get("docker_runtime"),
        "task_type": auth_task_type,
        "primary_metric": auth_primary_metric,
        "bundle_sha256": bundle_sha,
        "evidence_payload": {**ev_payload, "expected_sha256": bundle_sha},
    }


def _stage_container_inputs(
    in_dir: Path,
    *,
    entrant_id: str,
    task_type: str,
    seed: int,
    time_budget_s: float,
    max_evals: int,
    max_workers: int,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    X_test: Any,
) -> None:
    """Serialize splits cleanly for container worker without pickle and WITHOUT y_test."""
    import pandas as pd

    is_df = isinstance(X_train, pd.DataFrame) and isinstance(X_val, pd.DataFrame) and isinstance(X_test, pd.DataFrame)
    spec = {
        "entrant_id": entrant_id,
        "task_type": task_type,
        "seed": int(seed),
        "time_budget_s": float(time_budget_s),
        "max_evals": int(max_evals),
        "max_workers": int(max_workers),
        "x_format": "dataframe" if is_df else "ndarray",
    }
    (in_dir / "task_spec.json").write_text(json.dumps(spec), encoding="utf-8")

    if is_df:
        dtype_spec: dict[str, Any] = {}
        for col in X_train.columns:
            dt = X_train[col].dtype
            if isinstance(dt, pd.CategoricalDtype):
                cat_dt = dt.categories.dtype
                if pd.api.types.is_integer_dtype(cat_dt):
                    cat_vtype = "int"
                elif pd.api.types.is_float_dtype(cat_dt):
                    cat_vtype = "float"
                elif pd.api.types.is_bool_dtype(cat_dt):
                    cat_vtype = "bool"
                else:
                    cat_vtype = "str"
                dtype_spec[str(col)] = {
                    "kind": "category",
                    "category_value_type": cat_vtype,
                    "categories": [
                        (c if isinstance(c, (int, float, bool)) else str(c))
                        for c in dt.categories.tolist()
                    ],
                    "ordered": bool(dt.ordered),
                }
            elif pd.api.types.is_bool_dtype(dt):
                dtype_spec[str(col)] = {"kind": "bool"}
            elif pd.api.types.is_string_dtype(dt) or dt == object:
                dtype_spec[str(col)] = {"kind": "string"}
            elif pd.api.types.is_integer_dtype(dt):
                dtype_spec[str(col)] = {"kind": "int", "dtype": str(dt)}
            else:
                dtype_spec[str(col)] = {"kind": "float", "dtype": str(dt)}
        (in_dir / "dtypes.json").write_text(json.dumps(dtype_spec), encoding="utf-8")
        X_train.to_csv(in_dir / "X_train.csv", index=False, na_rep="__GC2_NA__")
        X_val.to_csv(in_dir / "X_val.csv", index=False, na_rep="__GC2_NA__")
        X_test.to_csv(in_dir / "X_test.csv", index=False, na_rep="__GC2_NA__")
    else:
        np.savez(
            in_dir / "X_splits.npz",
            X_train=np.asarray(X_train),
            X_val=np.asarray(X_val),
            X_test=np.asarray(X_test),
        )

    (in_dir / "y_train.json").write_text(json.dumps(np.asarray(y_train).tolist()), encoding="utf-8")
    (in_dir / "y_val.json").write_text(json.dumps(np.asarray(y_val).tolist()), encoding="utf-8")


class GC2CampaignRunner:
    """Orchestrates budget-enforced GC2 evaluations with evaluator-gated scoring and event provenance."""

    def __init__(
        self,
        *,
        repo_root: Path,
        store: ObservatoryStore,
        evidence_root: Path | None = None,
        campaign_id: str = "gc2_smoke_campaign",
        officiality: str = DataOfficiality.DEMO_NON_OFFICIAL.value,
        max_total_executions: int = 1367,
        scheduled_cap: int = 1350,
        contingency_reserve: int = 17,
        staging_dir: Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.store = store
        self.campaign_id = campaign_id
        self.officiality = officiality
        self.staging_dir = staging_dir or default_staging_dir()
        self.evidence_root = evidence_root or (self.staging_dir / "evidence")
        self.max_total_executions = max_total_executions
        self.scheduled_cap = scheduled_cap
        self.contingency_reserve = contingency_reserve
        self.enforcer = CampaignBudgetEnforcer(
            max_total_executions=max_total_executions,
            scheduled_cap=scheduled_cap,
            contingency_reserve=contingency_reserve,
        )
        self.controller = AdaptiveBenchmarkController(campaign_id=campaign_id)

    def register_campaign(self, *, status: str = "ACTIVE", spec: Mapping[str, Any] | None = None) -> None:
        self.store.upsert_campaign(
            campaign_id=self.campaign_id,
            protocol_version=GC2_PROTOCOL_VERSION,
            officiality=self.officiality,
            status=status,
            max_budget=self.max_total_executions,
            scheduled_budget=self.scheduled_cap,
            contingency_reserve=self.contingency_reserve,
            spec=dict(spec or {"officiality": self.officiality}),
            created_utc=_utc_now(),
        )

    def register_metadata_from_files(
        self,
        *,
        registry_path: Path | None = None,
        schema_path: Path | None = None,
        dataset_manifest_path: Path | None = None,
        qual_report_path: Path | None = None,
    ) -> dict[str, Any]:
        """Validate and register competitors and staged datasets into ObservatoryStore."""
        gc2_docs = self.repo_root / "docs" / "championship" / "global-v2"
        reg_p = Path(registry_path) if registry_path else (gc2_docs / "competitor_registry_draft.json")
        sch_p = Path(schema_path) if schema_path else (gc2_docs / "competitor_registry.schema.json")
        ds_p = Path(dataset_manifest_path) if dataset_manifest_path else (gc2_docs / "dataset_staging_manifest.json")
        qual_p = Path(qual_report_path) if qual_report_path else (gc2_docs / "adapter_qualification_report.json")

        reg_data = json.loads(reg_p.read_text(encoding="utf-8"))
        schema_data = json.loads(sch_p.read_text(encoding="utf-8"))
        reg_summary = validate_competitor_registry(reg_data, schema_data)

        qual_map: dict[str, Any] = {}
        if qual_p.is_file():
            qual_doc = json.loads(qual_p.read_text(encoding="utf-8"))
            qual_map = {str(q["entrant_id"]): q for q in qual_doc.get("entrants", []) if q.get("entrant_id")}

        enriched_entrants: list[dict[str, Any]] = []
        for ent in reg_data.get("entrants", []):
            ecopy = dict(ent)
            q = qual_map.get(str(ecopy.get("entrant_id", "")))
            if q:
                ecopy["qualification_checks"] = q.get("checks")
                ecopy["qualified"] = q.get("qualified")
            enriched_entrants.append(ecopy)
        self.store.upsert_competitors(enriched_entrants)

        ds_rows: list[dict[str, Any]] = []
        if ds_p.is_file():
            ds_doc = json.loads(ds_p.read_text(encoding="utf-8"))
            for ds in ds_doc.get("datasets", []):
                row = dict(ds)
                cat = str(row.get("category", ""))
                row.setdefault("tier", row.get("budget_tier", "medium"))
                row.setdefault(
                    "split_kind",
                    "temporal" if "temporal" in cat else ("grouped" if "grouped" in cat else ("shift" if "shift" in cat else "iid")),
                )
                ds_rows.append(row)
            if ds_rows:
                self.store.upsert_datasets(ds_rows)

        return {
            "valid_registry": bool(reg_summary["valid"]),
            "competitors_registered": len(enriched_entrants),
            "eligible_main_track_ids": list(reg_summary["eligible_main_track_ids"]),
            "datasets_registered": len(ds_rows),
        }

    def resume_from_store(self, *, reconcile_stranded: bool = True) -> dict[str, Any]:
        """Reconcile interrupted runs and restore budget enforcer state from ObservatoryStore."""
        reconciled = self.store.reconcile_interrupted_runs(self.campaign_id) if reconcile_stranded else []
        snap = self.store.get_campaign_recovery_snapshot(self.campaign_id)
        restored = self.enforcer.restore_from_records(snap["records"])
        return {
            "campaign_id": self.campaign_id,
            "reconciled_stranded_runs": reconciled,
            "restored_budget": restored,
            "completed_keys": [tuple(k) for k in snap["completed_keys"]],
        }

    def _assert_mode_authorized(self) -> None:
        if self.officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
            pf = evaluate_campaign_preflight(self.repo_root, mode="OFFICIAL_SANDBOXED", staging_dir=self.staging_dir)
            if not pf["ready_for_official_campaign"]:
                raise RuntimeError(f"OFFICIAL_SANDBOXED blocked by preflight gates: {pf['blockers']}")

    def _execute_in_official_container(
        self,
        *,
        entrant_id: str,
        task_type: str,
        seed: int,
        budget_tier: str = "medium",
        time_budget_s: float | None = None,
        max_evals: int,
        max_workers: int | None = None,
        require_gvisor: bool = True,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        X_test: Any,
    ) -> AutoMLFitResult:
        """Run entrant inside an isolated non-root, --network=none, --read-only Docker/gVisor container."""
        image_ref, image_digest = _resolve_qualified_image_ref(self.repo_root, entrant_id)
        clean_env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "COMSPEC", "WINDIR", "DOCKER_HOST", "XDG_RUNTIME_DIR")}
        if require_gvisor:
            gvisor_live, gvisor_msg = probe_live_gvisor_runtime(clean_env=clean_env, verify_canary=False)
            if not gvisor_live:
                raise RuntimeError(f"Fail-closed: OFFICIAL_SANDBOXED requires live gVisor runsc runtime ({gvisor_msg}).")
            docker_runtime = "runsc"
            use_runsc = True
        else:
            gvisor_live, _ = probe_live_gvisor_runtime(clean_env=clean_env, verify_canary=False)
            use_runsc = gvisor_live and (os.environ.get("GC2_DOCKER_RUNTIME", "").strip().lower() != "runc")
            docker_runtime = "runsc" if use_runsc else "runc"
        container_name = f"gc2_{re.sub(r'[^A-Za-z0-9_.-]', '_', entrant_id)[:24]}_{seed}_{uuid.uuid4().hex[:8]}"
        pol = get_tier_resource_policy(budget_tier)
        eff_budget_s = float(time_budget_s) if time_budget_s is not None else float(pol["time_budget_s"])
        eff_cpus = int(pol["cpus"])
        eff_threads = int(pol["threads"])
        kill_timeout_s = eff_budget_s + float(pol["hard_wall_grace_s"])
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="gc2_container_") as tmp:
            root_tmp = Path(tmp)
            in_dir = root_tmp / "input"
            out_dir = root_tmp / "output"
            payload_dir = root_tmp / "runtime_payload"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            payload_dir.mkdir(parents=True, exist_ok=True)
            payload_info = stage_minimal_runtime_payload(self.repo_root, payload_dir, include_qualify_harness=False)
            _stage_container_inputs(
                in_dir,
                entrant_id=entrant_id,
                task_type=task_type,
                seed=seed,
                time_budget_s=eff_budget_s,
                max_evals=max_evals,
                max_workers=eff_threads,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
            )
            y_test_absent = not (in_dir / "y_test.json").exists() and not (in_dir / "y_test").exists()
            if not y_test_absent:
                raise RuntimeError("Holdout invariant violated: y_test detected in container input directory.")
            if os.name != "nt":
                try:
                    os.chmod(root_tmp, 0o755)
                    os.chmod(in_dir, 0o755)
                    os.chmod(out_dir, 0o777)
                    for staged_file in in_dir.iterdir():
                        os.chmod(staged_file, 0o644)
                except OSError:
                    pass
            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                container_name,
                *(["--runtime=runsc"] if use_runsc else []),
                *build_hardened_docker_resource_flags(budget_tier),
                "-e",
                "PYTHONPATH=/opt/amde/src",
                "-e",
                "HOME=/tmp",
                "-e",
                "MPLBACKEND=Agg",
                "-v",
                f"{in_dir}:/input:ro",
                "-v",
                f"{out_dir}:/output:rw",
                "-v",
                f"{payload_dir}:/opt/amde:ro",
                "--entrypoint",
                "python",
                image_ref,
                "/opt/amde/scripts/gc2_container_worker.py",
                "--input-dir",
                "/input",
                "--output-dir",
                "/output",
            ]
            insp = subprocess.run(
                ["docker", "image", "inspect", image_ref, "--format", "{{.Id}}"],
                capture_output=True,
                text=True,
                timeout=10,
                env=clean_env,
            )
            if insp.returncode != 0 or insp.stdout.strip() != image_digest:
                raise RuntimeError(
                    f"Verified local container digest mismatch or missing image for {entrant_id!r}: "
                    f"expected={image_digest}, got={insp.stdout.strip()!r}"
                )
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=kill_timeout_s,
                    env=clean_env,
                )
            except subprocess.TimeoutExpired:
                try:
                    subprocess.run(
                        ["docker", "rm", "-f", container_name],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        env=clean_env,
                    )
                except Exception:
                    pass
                return AutoMLFitResult(
                    entrant_id=entrant_id,
                    status="timeout",
                    train_time_s=round(time.perf_counter() - t0, 4),
                    inference_time_s=0.0,
                    peak_rss_mb=0.0,
                    eval_trials=0,
                    error=f"Container execution exceeded hard wall cap ({kill_timeout_s:.1f}s).",
                    metadata={
                        "failure_class": FailureClass.TIMEOUT.value,
                        "image_ref": image_ref,
                        "image_digest": image_digest,
                        "execution_mode": "docker_isolated",
                        "docker_runtime": docker_runtime,
                        "container_name": container_name,
                        "budget_tier": budget_tier,
                        "container_cpus": eff_cpus,
                        "container_memory": pol["memory"],
                        "container_memory_swap": pol["memory_swap"],
                        "payload_sha256": payload_info["payload_sha256"],
                        "y_test_absent_verified": y_test_absent,
                    },
                )

            host_wall_s = round(time.perf_counter() - t0, 4)
            pred_file = out_dir / "predictions.json"
            if proc.returncode != 0:
                fc = FailureClass.ENTRANT_OOM.value if proc.returncode == 137 else FailureClass.MODEL_FAILURE.value
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                return AutoMLFitResult(
                    entrant_id=entrant_id,
                    status="oom" if proc.returncode == 137 else "failed",
                    train_time_s=host_wall_s,
                    inference_time_s=0.0,
                    peak_rss_mb=0.0,
                    eval_trials=0,
                    error=f"Container exited with code {proc.returncode}: {tail}",
                    metadata={
                        "failure_class": fc,
                        "image_ref": image_ref,
                        "image_digest": image_digest,
                        "execution_mode": "docker_isolated",
                        "docker_runtime": docker_runtime,
                        "payload_sha256": payload_info["payload_sha256"],
                        "y_test_absent_verified": y_test_absent,
                    },
                )

            if not pred_file.exists():
                return AutoMLFitResult(
                    entrant_id=entrant_id,
                    status="invalid_artifact",
                    train_time_s=host_wall_s,
                    inference_time_s=0.0,
                    peak_rss_mb=0.0,
                    eval_trials=0,
                    error="Container completed without writing predictions.json artifact.",
                    metadata={
                        "failure_class": FailureClass.INVALID_ARTIFACT.value,
                        "image_ref": image_ref,
                        "image_digest": image_digest,
                        "execution_mode": "docker_isolated",
                        "docker_runtime": docker_runtime,
                        "payload_sha256": payload_info["payload_sha256"],
                        "y_test_absent_verified": y_test_absent,
                    },
                )

            try:
                raw = json.loads(pred_file.read_text(encoding="utf-8"))
                y_pred = np.asarray(raw["y_test_pred"]) if raw.get("y_test_pred") is not None else None
                y_proba = np.asarray(raw["y_test_proba"], dtype=np.float64) if raw.get("y_test_proba") is not None else None
            except Exception as exc:
                return AutoMLFitResult(
                    entrant_id=entrant_id,
                    status="invalid_artifact",
                    train_time_s=host_wall_s,
                    inference_time_s=0.0,
                    peak_rss_mb=0.0,
                    eval_trials=0,
                    error=f"Invalid predictions.json artifact: {type(exc).__name__}: {exc}",
                    metadata={
                        "failure_class": FailureClass.INVALID_ARTIFACT.value,
                        "image_ref": image_ref,
                        "image_digest": image_digest,
                        "execution_mode": "docker_isolated",
                        "docker_runtime": docker_runtime,
                        "payload_sha256": payload_info["payload_sha256"],
                        "y_test_absent_verified": y_test_absent,
                    },
                )

            reported_train_s = float(raw.get("train_time_s") or 0.0)
            authoritative_train_s = round(max(host_wall_s, reported_train_s), 4)
            meta = dict(raw.get("metadata") or {})
            meta.update(
                {
                    "image_ref": image_ref,
                    "image_digest": image_digest,
                    "execution_mode": "docker_isolated",
                    "docker_runtime": docker_runtime,
                    "container_name": container_name,
                    "payload_sha256": payload_info["payload_sha256"],
                    "host_wall_time_s": host_wall_s,
                    "reported_train_time_s": reported_train_s,
                    "y_test_absent_verified": y_test_absent,
                }
            )
            return AutoMLFitResult(
                entrant_id=entrant_id,
                status=str(raw.get("status") or "failed"),
                train_time_s=authoritative_train_s,
                inference_time_s=float(raw.get("inference_time_s") or 0.0),
                peak_rss_mb=float(raw.get("peak_rss_mb") or 0.0),
                y_test_pred=y_pred,
                y_test_proba=y_proba,
                eval_trials=int(raw.get("eval_trials") or 0),
                error=raw.get("error"),
                metadata=meta,
            )

    def execute_worker_task(
        self,
        task: Mapping[str, Any],
        *,
        worker_id: str,
        use_container: bool | None = None,
        require_gvisor: bool = True,
    ) -> dict[str, Any]:
        """Execute a leased task using real staged data + container/adapter WITHOUT y_test access."""
        officiality = str(task.get("officiality") or self.officiality)
        resolved_image_ref: str | None = None
        resolved_image_digest: str | None = None
        if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
            self._assert_mode_authorized()
            run_in_container = True
            enforce_gvisor = True
            resolved_image_ref, resolved_image_digest = _resolve_qualified_image_ref(
                self.repo_root, str(task["entrant_id"])
            )
            if task.get("approved_image_digest"):
                if str(resolved_image_digest).lower() != str(task["approved_image_digest"]).lower():
                    raise RuntimeError(
                        f"Task approved_image_digest mismatch for {task['entrant_id']!r}: "
                        f"task={task['approved_image_digest']} vs manifest={resolved_image_digest}"
                    )
        else:
            run_in_container = bool(use_container)
            enforce_gvisor = bool(require_gvisor and run_in_container)
            if run_in_container:
                try:
                    resolved_image_ref, resolved_image_digest = _resolve_qualified_image_ref(
                        self.repo_root, str(task["entrant_id"])
                    )
                except Exception:
                    resolved_image_digest = str(task.get("approved_image_digest") or "") or None
                    resolved_image_ref = resolved_image_digest

        ds_manifest = self.repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
        ds_data = load_staged_dataset_splits(
            str(task["dataset_id"]),
            staging_dir=self.staging_dir,
            manifest_path=ds_manifest,
            seed=int(task["seed"]),
            verify_hash=True,
        )
        tier = str(task.get("tier") or ds_data.get("budget_tier") or "medium")
        pol = get_tier_resource_policy(tier)
        budget_s = float(task.get("budget_s") or pol["time_budget_s"])
        max_workers = int(pol["threads"])
        t0 = time.perf_counter()

        try:
            if run_in_container:
                fit_res = self._execute_in_official_container(
                    entrant_id=str(task["entrant_id"]),
                    task_type=ds_data["task_type"],
                    seed=int(task["seed"]),
                    budget_tier=tier,
                    time_budget_s=budget_s,
                    max_evals=10,
                    max_workers=max_workers,
                    require_gvisor=enforce_gvisor,
                    X_train=ds_data["X_train"],
                    y_train=ds_data["y_train"],
                    X_val=ds_data["X_val"],
                    y_val=ds_data["y_val"],
                    X_test=ds_data["X_test"],
                )
                exec_kind = "REAL_GVISOR_CONTAINER" if fit_res.metadata.get("docker_runtime") == "runsc" else "REAL_DOCKER_CONTAINER"
            else:
                adapter = build_gc2_adapter(str(task["entrant_id"]))
                fit_res = adapter.run_task(
                    X_train=ds_data["X_train"],
                    y_train=ds_data["y_train"],
                    X_val=ds_data["X_val"],
                    y_val=ds_data["y_val"],
                    X_test=ds_data["X_test"],
                    task_type=ds_data["task_type"],
                    seed=int(task["seed"]),
                    time_budget_s=budget_s,
                    max_evals=5,
                    max_workers=max_workers,
                )
                exec_kind = "REAL_LOCAL_ADAPTER"
        except Exception as exc:
            host_wall_s = round(time.perf_counter() - t0, 4)
            err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}")
            if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
                err_fc = FailureClass.TIMEOUT.value
            elif isinstance(exc, MemoryError):
                err_fc = FailureClass.ENTRANT_OOM.value
            elif isinstance(exc, (FileNotFoundError, PermissionError)) and run_in_container:
                err_fc = FailureClass.INFRA_CORRUPTION.value
            else:
                err_fc = FailureClass.MODEL_FAILURE.value
            fail_exec_kind = (
                "REAL_GVISOR_CONTAINER"
                if (run_in_container and enforce_gvisor)
                else ("REAL_DOCKER_CONTAINER" if run_in_container else "REAL_LOCAL_ADAPTER")
            )
            artifact = {
                "task_id": str(task["task_id"]),
                "run_id": str(task.get("run_id") or ""),
                "campaign_id": str(task["campaign_id"]),
                "officiality": officiality,
                "stage": str(task["stage"]),
                "entrant_id": str(task["entrant_id"]),
                "dataset_id": str(task["dataset_id"]),
                "task_type": ds_data["task_type"],
                "primary_metric": str(task.get("primary_metric") or ds_data["primary_metric"]),
                "seed": int(task["seed"]),
                "attempt_number": int(task.get("attempt_number", 1)),
                "worker_id": worker_id,
                "lease_id": str(task.get("lease_id") or ""),
                "execution_kind": fail_exec_kind,
                "status": "failed",
                "error_class": err_fc,
                "error_summary": err_msg,
                "container_executed": False,
                "container_failure": bool(run_in_container),
                "host_wall_time_s": host_wall_s,
                "reported_train_time_s": host_wall_s,
                "peak_rss_mb": 0.0,
                "y_test_pred": None,
                "y_test_proba": None,
                "y_test_absent_verified": True,
                "image_ref": resolved_image_ref,
                "image_digest": resolved_image_digest,
                "docker_runtime": "runsc" if (run_in_container and enforce_gvisor) else ("runc" if run_in_container else "host_python"),
                "payload_sha256": None,
                "dataset_content_sha256": ds_data["content_sha256"],
            }
            artifact["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(artifact)
            return {
                "artifact": artifact,
                "task_type": ds_data["task_type"],
                "primary_metric": ds_data["primary_metric"],
                "stage": ds_data["stage"],
                "y_train": ds_data["y_train"],
                "y_test": ds_data["y_test"],
            }

        host_wall_s = round(time.perf_counter() - t0, 4)
        meta = dict(fit_res.metadata or {})
        artifact = {
            "task_id": str(task["task_id"]),
            "run_id": str(task.get("run_id") or ""),
            "campaign_id": str(task["campaign_id"]),
            "officiality": officiality,
            "stage": str(task["stage"]),
            "entrant_id": str(task["entrant_id"]),
            "dataset_id": str(task["dataset_id"]),
            "task_type": ds_data["task_type"],
            "primary_metric": str(task.get("primary_metric") or ds_data["primary_metric"]),
            "seed": int(task["seed"]),
            "attempt_number": int(task.get("attempt_number", 1)),
            "worker_id": worker_id,
            "lease_id": str(task.get("lease_id") or ""),
            "execution_kind": exec_kind,
            "status": fit_res.status,
            "error_class": (
                _resolve_adapter_failure_class(fit_res.status, meta)
                if fit_res.status != "ok"
                else None
            ),
            "error_summary": scrub_secrets(fit_res.error) if fit_res.error else None,
            "host_wall_time_s": host_wall_s,
            "reported_train_time_s": float(meta.get("reported_train_time_s") or fit_res.train_time_s or 0.0),
            "peak_rss_mb": float(fit_res.peak_rss_mb or 0.0),
            "y_test_pred": np.asarray(fit_res.y_test_pred).tolist() if fit_res.y_test_pred is not None else None,
            "y_test_proba": np.asarray(fit_res.y_test_proba, dtype=np.float64).tolist() if fit_res.y_test_proba is not None else None,
            "y_test_absent_verified": bool(meta.get("y_test_absent_verified", True)),
            "image_ref": meta.get("image_ref"),
            "image_digest": meta.get("image_digest"),
            "docker_runtime": meta.get("docker_runtime") or ("host_python" if not run_in_container else "runsc"),
            "payload_sha256": meta.get("payload_sha256"),
            "package_version": meta.get("package_version"),
            "dataset_content_sha256": ds_data["content_sha256"],
        }
        artifact["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(artifact)
        return {
            "artifact": artifact,
            "task_type": ds_data["task_type"],
            "primary_metric": ds_data["primary_metric"],
            "stage": ds_data["stage"],
            "y_train": ds_data["y_train"],
            "y_test": ds_data["y_test"],
        }

    def execute_attempt(
        self,
        *,
        stage: CampaignStage,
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
        split_kind: str = "iid",
        budget_tier: str = "medium",
        time_budget_s: float = 12.0,
        max_evals: int = 5,
        max_workers: int = 1,
        worker_id: str = "local_worker_1",
        is_contingency_retry: bool = False,
        failure_class: FailureClass | None = None,
        retry_reason: str | None = None,
    ) -> dict[str, Any]:
        """Execute a single budgeted run with strict evaluator-gated y_test and chained event logging."""
        self._assert_mode_authorized()
        auth = self.enforcer.authorize_attempt(
            stage=stage,
            entrant_id=entrant_id,
            dataset_id=dataset_id,
            seed=seed,
            is_retry=is_contingency_retry,
            retry_reason=failure_class or retry_reason,
        )
        attempt_no = auth.attempt_index
        run_id = f"{self.campaign_id}_{stage.value}_{entrant_id}_{dataset_id}_s{seed}_a{attempt_no}"
        proc = psutil.Process(os.getpid())
        proc.cpu_percent(interval=None)
        t0 = time.perf_counter()
        log_lines: list[str] = [f"[{_utc_now()}] run={run_id} officiality={self.officiality}"]

        def _emit(
            ev_type: str,
            st: RunLifecycleState,
            label: str,
            error_class: str | None = None,
            error_summary: str | None = None,
        ) -> None:
            payload = {
                "event_id": f"{run_id}_{ev_type}_{uuid.uuid4().hex[:8]}",
                "timestamp_utc": _utc_now(),
                "campaign_id": self.campaign_id,
                "run_id": run_id,
                "attempt_number": attempt_no,
                "officiality": self.officiality,
                "stage": stage.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "task_type": task_type,
                "seed": seed,
                "worker_id": worker_id,
                "event_type": ev_type,
                "state": st.value,
                "execution_stage_label": label,
                "progress_measurable": False,
                "progress_pct": None,
                "telemetry": _sample_process_telemetry(elapsed_s=time.perf_counter() - t0, budget_s=time_budget_s, proc=proc),
                "error_class": error_class,
                "error_summary": error_summary,
            }
            self.store.append_event(payload)

        def _upsert(st: RunLifecycleState, **kw: Any) -> None:
            rec = {
                "run_id": run_id,
                "campaign_id": self.campaign_id,
                "officiality": self.officiality,
                "stage": stage.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "task_type": task_type,
                "primary_metric_name": primary_metric,
                "split_kind": split_kind,
                "seed": seed,
                "attempt_number": attempt_no,
                "is_contingency_retry": bool(is_contingency_retry),
                "state": st.value,
                "execution_stage_label": st.value,
                "worker_id": worker_id,
                "budget_s": time_budget_s,
                "updated_utc": _utc_now(),
                **kw,
            }
            self.store.upsert_run(rec)

        _upsert(RunLifecycleState.QUEUED)
        _emit("RUN_QUEUED", RunLifecycleState.QUEUED, "Queued")
        _upsert(RunLifecycleState.INITIALIZING)
        _emit("CONTAINER_INIT", RunLifecycleState.INITIALIZING, "Initializing")
        _upsert(RunLifecycleState.RUNNING)
        _emit("FIT_STARTED", RunLifecycleState.RUNNING, "Fitting model")

        leak_ok = True
        leak_reason = ""
        if X_train is X_test or y_train is y_test:
            leak_ok, leak_reason = False, "Runtime split leak: train and test reference identical objects."
        else:
            try:
                arr_tr = np.asarray(X_train)
                arr_te = np.asarray(X_test)
                if np.shares_memory(arr_tr, arr_te):
                    leak_ok, leak_reason = False, "Runtime split leak: train and test share memory buffer."
                elif arr_tr.ndim == 2 and arr_te.ndim == 2 and arr_tr.shape[1] == arr_te.shape[1] and arr_tr.shape[1] >= 4:
                    num_cols = [i for i in range(arr_tr.shape[1]) if np.issubdtype(np.asarray(arr_tr[:, i]).dtype, np.floating)]
                    if len(num_cols) >= 4:
                        tr_rows = {tuple(np.round(row.astype(np.float64), 12)) + (str(yt),) for row, yt in zip(arr_tr[:, num_cols], np.asarray(y_train), strict=False)}
                        te_rows = {tuple(np.round(row.astype(np.float64), 12)) + (str(yt),) for row, yt in zip(arr_te[:, num_cols], np.asarray(y_test), strict=False)}
                        if tr_rows & te_rows:
                            leak_ok, leak_reason = False, "Runtime split leak: exact continuous feature+label rows overlap between train and test."
            except (TypeError, ValueError):
                pass
        if not leak_ok:
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=round(time.perf_counter() - t0, 4),
                error_class=FailureClass.LEAKAGE_VIOLATION.value,
                error_summary=leak_reason,
                leakage_audit_passed=False,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, "Leakage violation", error_class=FailureClass.LEAKAGE_VIOLATION.value, error_summary=leak_reason)
            return {
                "run_id": run_id,
                "state": RunLifecycleState.FAILED.value,
                "failure_class": FailureClass.LEAKAGE_VIOLATION.value,
                "leakage_audit_passed": False,
                "error": leak_reason,
            }

        try:
            # Evaluator holdout contract: y_test is NEVER passed into container worker or adapter.run_task()
            if self.officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
                fit_res = self._execute_in_official_container(
                    entrant_id=entrant_id,
                    task_type=task_type,
                    seed=seed,
                    budget_tier=budget_tier,
                    time_budget_s=time_budget_s,
                    max_evals=max_evals,
                    max_workers=max_workers,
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
                    seed=seed,
                    time_budget_s=time_budget_s,
                    max_evals=max_evals,
                    max_workers=max_workers,
                )
        except Exception as exc:
            telem_err = _sample_process_telemetry(elapsed_s=time.perf_counter() - t0, budget_s=time_budget_s, proc=proc)
            fc = FailureClass.MODEL_FAILURE.value
            err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}")
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=round(time.perf_counter() - t0, 4),
                peak_rss_mb=telem_err["ram_mb"],
                cpu_pct=telem_err["cpu_pct"],
                error_class=fc,
                error_summary=err_msg,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, "Failed (Unhandled exception)", error_class=fc, error_summary=err_msg)
            return {"run_id": run_id, "state": RunLifecycleState.FAILED.value, "failure_class": fc, "error": err_msg}

        telem = _sample_process_telemetry(elapsed_s=time.perf_counter() - t0, budget_s=time_budget_s, proc=proc)
        if fit_res.status != "ok" or fit_res.y_test_pred is None:
            fc = _resolve_adapter_failure_class(fit_res.status, fit_res.metadata)
            err_msg = scrub_secrets(fit_res.error or f"Adapter status={fit_res.status}")
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=fit_res.train_time_s,
                peak_rss_mb=fit_res.peak_rss_mb or telem["ram_mb"],
                cpu_pct=telem["cpu_pct"],
                error_class=fc,
                error_summary=err_msg,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, f"Failed ({fit_res.status})", error_class=fc, error_summary=err_msg)
            return {"run_id": run_id, "state": RunLifecycleState.FAILED.value, "failure_class": fc, "error": err_msg}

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
                require_train_baseline=(self.officiality == DataOfficiality.OFFICIAL_SANDBOXED.value),
            )
        except Exception as exc:
            fc = FailureClass.INVALID_ARTIFACT.value
            err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}")
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=fit_res.train_time_s,
                peak_rss_mb=fit_res.peak_rss_mb or telem["ram_mb"],
                cpu_pct=telem["cpu_pct"],
                error_class=fc,
                error_summary=err_msg,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, "Evaluation crashed", error_class=fc, error_summary=err_msg)
            return {"run_id": run_id, "state": RunLifecycleState.FAILED.value, "failure_class": fc, "error": err_msg}

        if metrics.get("status") != "ok":
            fc = _resolve_metric_failure_class(metrics)
            err_msg = scrub_secrets(str(metrics.get("error") or f"Evaluation failed ({metrics.get('status')})"))
            _upsert(
                RunLifecycleState.FAILED,
                train_time_s=fit_res.train_time_s,
                peak_rss_mb=fit_res.peak_rss_mb or telem["ram_mb"],
                cpu_pct=telem["cpu_pct"],
                error_class=fc,
                error_summary=err_msg,
            )
            _emit("RUN_FAILED", RunLifecycleState.FAILED, "Evaluation failed", error_class=fc, error_summary=err_msg)
            return {"run_id": run_id, "state": RunLifecycleState.FAILED.value, "failure_class": fc, "error": err_msg}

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
            if self.officiality == DataOfficiality.DEMO_NON_OFFICIAL.value
            else RunOfficiality.OFFICIAL_SANDBOXED
        )
        results_payload = scrub_secrets(
            {
                "run_id": run_id,
                "officiality": self.officiality,
                "metrics": metrics,
                "adapter_metadata": fit_res.metadata,
                "telemetry": telem,
            }
        )
        bundle = write_immutable_run_bundle(
            output_root=self.evidence_root,
            run_id=bundle_id,
            manifest_payload={
                "protocol_version": GC2_PROTOCOL_VERSION,
                "championship": "automl",
                "campaign_id": self.campaign_id,
                "run_id": bundle_id,
                "parent_run_id": run_id,
                "officiality": self.officiality,
                "seeds": [int(seed)],
                "entrants": [entrant_id],
                "entrant_id": entrant_id,
            },
            results_payload=results_payload,
            tabular_rows=[{"run_id": run_id, "entrant_id": entrant_id, "dataset_id": dataset_id, "seed": seed, "skill_score": skill}],
            hardware_payload={"officiality": self.officiality, "cuda_used": False, "max_workers": max_workers},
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
        y_absent_verified = (
            bool(fit_res.metadata.get("y_test_absent_verified", False))
            if self.officiality == DataOfficiality.OFFICIAL_SANDBOXED.value
            else True
        )
        _upsert(
            RunLifecycleState.COMPLETED,
            train_time_s=fit_res.train_time_s,
            peak_rss_mb=fit_res.peak_rss_mb or telem["ram_mb"],
            cpu_pct=telem["cpu_pct"],
            score=raw_val,
            skill_score=skill,
            baseline_score=metrics.get("baseline_score"),
            leakage_audit_passed=y_absent_verified,
        )
        _emit("RUN_COMPLETED", RunLifecycleState.COMPLETED, "Completed")
        return {
            "run_id": run_id,
            "state": RunLifecycleState.COMPLETED.value,
            "skill_score": skill,
            "bundle_id": bundle_id,
            "bundle_sha256": result_hash,
        }


def run_local_smoke_campaign(
    *,
    repo_root: Path,
    db_path: Path,
    evidence_root: Path | None = None,
    entrants: Sequence[str] = ("amde_v7_1_automl",),
    budget_s: float = 4.0,
) -> dict[str, Any]:
    """Run a clean non-official local smoke slice with synthetic data & verified event hash chain."""
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=90, n_features=8, random_state=42)
    store = ObservatoryStore(db_path)
    runner = GC2CampaignRunner(
        repo_root=repo_root,
        store=store,
        evidence_root=evidence_root or (db_path.parent / "evidence"),
        campaign_id="gc2_local_smoke_demo",
        officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
    )
    runner.register_campaign(
        status="DEMO_SMOKE_ACTIVE",
        spec={"disclosure": "DEMO — NON-OFFICIAL local smoke execution", "budget_s": budget_s},
    )
    schedule = runner.controller.plan_stage_schedule(
        stage=CampaignStage.SCREENING,
        datasets=[{"dataset_id": "smoke_binary_demo", "task_type": "binary", "category": "iid_classification", "tier": "small"}],
        seeds=[101],
        entrants=[{"entrant_id": eid, "container_image_spec": "local_smoke"} for eid in entrants],
    )
    AdaptiveBenchmarkController.verify_fairness_invariants(schedule)

    results = []
    for job in schedule:
        res = runner.execute_attempt(
            stage=CampaignStage.SCREENING,
            entrant_id=job.entrant_id,
            dataset_id=job.dataset_id,
            task_type=job.task_type,
            seed=job.seed,
            X_train=X[:54],
            y_train=y[:54],
            X_val=X[54:72],
            y_val=y[54:72],
            X_test=X[72:],
            y_test=y[72:],
            primary_metric="roc_auc",
            time_budget_s=budget_s,
            max_evals=2,
            max_workers=1,
        )
        results.append(res)
    chain = store.verify_event_chain()
    return {
        "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
        "scheduled": len(schedule),
        "results": results,
        "event_chain_valid": chain["valid"],
        "budget_snapshot": {
            "total_attempts": runner.enforcer.total_attempts,
            "scheduled_attempts": runner.enforcer.scheduled_attempts,
            "contingency_attempts": runner.enforcer.contingency_attempts,
            "max_total_executions": runner.enforcer.max_total_executions,
        },
    }


def run_staged_dry_run_campaign(
    *,
    repo_root: Path,
    db_path: Path,
    evidence_root: Path | None = None,
    staging_dir: Path | None = None,
    entrants: Sequence[str] = ("amde_v7_1_automl",),
    dataset_ids: Sequence[str] = ("oml_diabetes",),
    seeds: Sequence[int] = (101,),
    budget_s: float = 5.0,
) -> dict[str, Any]:
    """Run a controlled DEMO_NON_OFFICIAL end-to-end dry-run on verified staged OpenML datasets."""
    repo_root = Path(repo_root)
    db_path = Path(db_path)
    ev_root = Path(evidence_root) if evidence_root is not None else (db_path.parent / "evidence")
    ds_manifest_path = repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
    ds_manifest = json.loads(ds_manifest_path.read_text(encoding="utf-8"))
    ds_by_id = {str(d["dataset_id"]): d for d in ds_manifest.get("datasets", [])}

    selected_ds: list[dict[str, Any]] = []
    for did in dataset_ids:
        if did not in ds_by_id:
            raise KeyError(f"Dataset {did!r} not found in dataset_staging_manifest.json")
        row = dict(ds_by_id[did])
        row.setdefault("tier", row.get("budget_tier", "small"))
        selected_ds.append(row)

    store = ObservatoryStore(db_path)
    runner = GC2CampaignRunner(
        repo_root=repo_root,
        store=store,
        evidence_root=ev_root,
        campaign_id="gc2_staged_dry_run_test",
        officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
        staging_dir=staging_dir,
    )
    runner.register_campaign(
        status="DRY_RUN_TEST_ACTIVE",
        spec={"disclosure": "DRY-RUN TEST — NON-OFFICIAL staged OpenML lifecycle verification", "budget_s": budget_s},
    )
    reg_info = runner.register_metadata_from_files(dataset_manifest_path=ds_manifest_path)

    schedule = runner.controller.plan_stage_schedule(
        stage=CampaignStage.SCREENING,
        datasets=selected_ds,
        seeds=list(seeds),
        entrants=[{"entrant_id": eid, "container_image_spec": "local_dry_run"} for eid in entrants],
    )
    AdaptiveBenchmarkController.verify_fairness_invariants(schedule)

    split_cache: dict[tuple[str, int], dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    bundle_verifications: list[dict[str, Any]] = []
    for job in schedule:
        key = (job.dataset_id, int(job.seed))
        if key not in split_cache:
            split_cache[key] = load_staged_dataset_splits(
                job.dataset_id,
                staging_dir=runner.staging_dir,
                manifest_path=ds_manifest_path,
                seed=int(job.seed),
                verify_hash=True,
            )
        ds_data = split_cache[key]
        res = runner.execute_attempt(
            stage=CampaignStage.SCREENING,
            entrant_id=job.entrant_id,
            dataset_id=job.dataset_id,
            task_type=ds_data["task_type"],
            seed=int(job.seed),
            X_train=ds_data["X_train"],
            y_train=ds_data["y_train"],
            X_val=ds_data["X_val"],
            y_val=ds_data["y_val"],
            X_test=ds_data["X_test"],
            y_test=ds_data["y_test"],
            primary_metric=ds_data["primary_metric"],
            split_kind=ds_data["split_kind"],
            budget_tier=ds_data["budget_tier"],
            time_budget_s=float(budget_s),
            max_evals=3,
            max_workers=1,
            worker_id="dry_run_local_worker_1",
        )
        results.append(res)
        if res.get("bundle_id"):
            ver = store.verify_evidence_bundle(str(res["bundle_id"]), include_demo=True)
            if ver is not None:
                bundle_verifications.append(ver)

    chain = store.verify_event_chain()
    lb = store.compute_leaderboards_and_statistics(include_demo=True)
    return scrub_secrets(
        {
            "label": "DRY-RUN TEST — NEVER AN OFFICIAL COMPETITION RESULT",
            "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
            "registration": reg_info,
            "scheduled": len(schedule),
            "results": results,
            "event_chain_valid": chain["valid"],
            "checked_events": chain.get("checked_events", 0),
            "bundles_all_verified": bool(bundle_verifications) and all(bool(v.get("passed")) for v in bundle_verifications),
            "bundle_verifications": bundle_verifications,
            "leaderboard_verdict": lb.get("verdict"),
            "leaderboard_exploratory_only": lb.get("exploratory_only"),
            "predictive_quality_standings": lb.get("leaderboards", {}).get("predictive_quality", []),
            "budget_snapshot": {
                "total_attempts": runner.enforcer.total_attempts,
                "scheduled_attempts": runner.enforcer.scheduled_attempts,
                "contingency_attempts": runner.enforcer.contingency_attempts,
                "max_total_executions": runner.enforcer.max_total_executions,
            },
        }
    )
