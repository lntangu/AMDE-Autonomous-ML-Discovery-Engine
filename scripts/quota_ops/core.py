#!/usr/bin/env python3
"""Unified deterministic CLI for AIM ULTRA quota efficiency and engineering ops (v1.1).

Reuses canonical AMDE modules:
- src/amde/arena/artifacts/hashing.py (sha256_file, canonical_json_sha256)
- src/amde/aim_ultra/resources.py & resource_v2.py (probe_host_resources, probe_gpu_vram_subprocess)
- src/amde/arena/datasets/leakage_audit.py & validation/split.py (lazy via ml_ops.py)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = REPO_ROOT / "src"
for _p in (str(SCRIPT_DIR.parent), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from amde.arena.artifacts.hashing import canonical_json_sha256, safe_json_loads, sha256_file
from quota_ops import SCHEMA_VERSION, TOOLKIT_VERSION
from quota_ops.ml_ops import (
    _is_strict_int,
    _is_strict_number,
    compare_benchmarks,
    inspect_checkpoint,
    inspect_dataset,
    summarize_training_log,
)

IMPORT_CACHE_VERSION = "import-graph-v2"
AFFECTED_POLICY_VERSION = "affected-policy-v2"
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Verified environment model identifiers (see docs/quota-ops/ENVIRONMENT_AUDIT.md).
VERIFIED_MODELS = {
    "tier_a_principal": "Gemini Helium (XHigh)",
    "tier_a_alt_frontier": "Gemini Neon (XHigh)",
    "tier_b_orchestrator": "Orchestrator (Neon)",
    "tier_b_orchestrator_alt": "Orchestrator (Carbon)",
    "tier_b_executor": "Gemini Hydrogen (Medium)",
    "tier_c_workflow_default": "flash",
    "tier_c_workflow_bulk": "flash_lite",
    "tier_d_deterministic": "NONE (local deterministic script)",
}
VERIFIED_MODEL_SET = frozenset(
    {
        "inherit",
        "flash_lite",
        "flash",
        "pro",
        "Gemini Neon (Low)",
        "Gemini Neon (Medium)",
        "Gemini Neon (High)",
        "Gemini Neon (XHigh)",
        "Gemini Carbon (Low)",
        "Gemini Carbon (Medium)",
        "Gemini Carbon (High)",
        "Gemini Helium (Low)",
        "Gemini Helium (Medium)",
        "Gemini Helium (High)",
        "Gemini Helium (XHigh)",
        "Gemini Hydrogen (Low)",
        "Gemini Hydrogen (Medium)",
        "Gemini Hydrogen (High)",
        "Gemini Hydrogen (XHigh)",
        "Orchestrator (Neon)",
        "Orchestrator (Carbon)",
    }
)

_TIER_A_TASKS = frozenset(
    {
        "architecture",
        "invariants",
        "complex_algorithm",
        "root_cause",
        "security_arch",
        "concurrency",
        "cross_subsystem",
        "research_decision",
        "training_strategy",
        "critical_review",
        "acceptance_gate",
    }
)
_TIER_B_TASKS = frozenset(
    {
        "implementation",
        "small_multifile",
        "adapter_migration",
        "test_generation",
        "routine_debug",
        "docs_update",
        "structured_refactor",
    }
)
_TIER_C_TASKS = frozenset(
    {
        "classification",
        "simple_inspection",
        "doc_check",
        "mechanical_test_review",
        "summary",
        "structured_extraction",
        "file_audit",
        "bulk_validation",
    }
)
_TIER_D_TASKS = frozenset(
    {
        "hashing",
        "git_state",
        "changed_files",
        "manifest",
        "dependency_extract",
        "test_exec",
        "test_parse",
        "benchmark_agg",
        "dedup",
        "artifact_verify",
        "resource_probe",
        "checkpoint_inspect",
        "inventory",
        "static_check",
        "ledger_validate",
    }
)

_VALID_QUOTA_MODES = frozenset({"high", "moderate", "low", "unknown"})
_VALID_QUOTA_SOURCES = frozenset({"unavailable", "reset_expected_unconfirmed", "ui_observed", "cli_usage"})
_OBSERVED_QUOTA_SOURCES = frozenset({"ui_observed", "cli_usage"})
_VALID_LEDGER_STATUSES = frozenset({"PASS", "FAIL", "INCONCLUSIVE", "BLOCKED", "SKIPPED", "NOT_RUN"})


def _atomic_write_json(target: Path, payload: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _clean_git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}


def _run_git(root: Path, args: list[str], *, timeout_s: float = 30.0) -> subprocess.CompletedProcess[str]:
    git_exe = shutil.which("git")
    if git_exe is None:
        raise FileNotFoundError("git executable not found on PATH")
    return subprocess.run(
        [git_exe, *args],
        cwd=str(root),
        env=_clean_git_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )


def probe_host_resources() -> dict[str, Any]:
    """Reuse canonical AMDE AIM ULTRA resource probes (zero torch/sklearn imports)."""
    try:
        from amde.aim_ultra.resource_v2 import probe_gpu_vram_subprocess
        from amde.aim_ultra.resources import probe_host_resources as canonical_probe

        host = canonical_probe()
        gpu = probe_gpu_vram_subprocess(timeout_s=5.0)
        return {
            "source": "amde.aim_ultra.resource_v2",
            "python": sys.version.split()[0],
            "logical_cpus": host.logical_cpus,
            "ram_total_gib": round(host.total_ram_gib, 2) if host.total_ram_gib is not None else None,
            "ram_free_gib": round(host.free_ram_gib, 2) if host.free_ram_gib is not None else None,
            "gpu": gpu or None,
        }
    except Exception as exc:
        return {
            "source": "unavailable",
            "python": sys.version.split()[0],
            "error": f"{type(exc).__name__}:{exc}",
            "logical_cpus": os.cpu_count(),
            "ram_total_gib": None,
            "ram_free_gib": None,
            "gpu": None,
        }


def get_git_state(root: Path, base_ref: str | None = None) -> dict[str, Any]:
    """Return deterministic git repository state using NUL-delimited status (-z -uall)."""
    if base_ref is not None and (not base_ref.strip() or base_ref.startswith("-")):
        return {"ok": False, "error": f"unsafe_base_ref:{base_ref!r}"}

    try:
        branch_res = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
        head_res = _run_git(root, ["rev-parse", "HEAD"])
        status_res = _run_git(root, ["status", "--porcelain=v1", "-z", "-uall"])
        wt_res = _run_git(root, ["worktree", "list", "--porcelain"])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"git_invocation_failed:{exc}"}

    if branch_res.returncode != 0 or head_res.returncode != 0 or status_res.returncode != 0 or wt_res.returncode != 0:
        return {
            "ok": False,
            "error": (status_res.stderr or head_res.stderr or branch_res.stderr or wt_res.stderr).strip(),
        }

    staged: list[str] = []
    unstaged: list[str] = []
    untracked: list[str] = []
    tokens = status_res.stdout.split("\x00")
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if len(entry) < 4:
            continue
        x, y = entry[0], entry[1]
        rel = entry[3:].replace("\\", "/")
        if x in {"R", "C"} and i < len(tokens):
            # In -z format, rename/copy entry has new path first then original path.
            i += 1
        if x == "?" and y == "?":
            untracked.append(rel)
        else:
            if x != " ":
                staged.append(rel)
            if y != " ":
                unstaged.append(rel)

    diff_base_files: list[str] = []
    if base_ref:
        try:
            diff_res = _run_git(root, ["diff", "--name-only", "-z", f"{base_ref}...HEAD"])
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": f"git_diff_failed:{exc}"}
        if diff_res.returncode != 0:
            return {"ok": False, "error": f"git_diff_failed:{diff_res.stderr.strip()}"}
        diff_base_files = sorted(
            p.replace("\\", "/") for p in diff_res.stdout.split("\x00") if p
        )

    worktree_count = sum(1 for line in wt_res.stdout.splitlines() if line.startswith("worktree "))
    changed_union = sorted(set(staged) | set(unstaged) | set(untracked) | set(diff_base_files))
    head = head_res.stdout.strip()
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "toolkit_version": TOOLKIT_VERSION,
        "root": str(root),
        "branch": branch_res.stdout.strip(),
        "head": head,
        "head_short": head[:12],
        "dirty": bool(staged or unstaged or untracked),
        "counts": {
            "staged": len(staged),
            "unstaged": len(unstaged),
            "untracked": len(untracked),
            "diff_from_base": len(diff_base_files),
            "changed_union": len(changed_union),
            "worktrees": worktree_count,
        },
        "staged": sorted(staged),
        "unstaged": sorted(unstaged),
        "untracked": sorted(untracked),
        "diff_from_base": diff_base_files,
        "changed_files": changed_union,
        "host": probe_host_resources(),
    }


def _default_cache_dir(root: Path) -> Path:
    root_hash = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / "amde_quota_ops" / root_hash


def _module_name_for_path(rel: str) -> str | None:
    if not rel.endswith(".py"):
        return None
    posix = rel.replace("\\", "/")
    if posix.startswith("src/"):
        mod = posix[4:-3].replace("/", ".")
    elif posix.startswith(("tests/", "scripts/")):
        mod = posix[:-3].replace("/", ".")
    else:
        return None
    if mod.endswith(".__init__"):
        mod = mod[: -len(".__init__")]
    return mod


def _extract_imports(file_path: Path, own_module: str | None) -> tuple[set[str], bool, str | None]:
    """Return (static_imports, uses_dynamic_import, parse_error)."""
    try:
        source = file_path.read_text(encoding="utf-8", errors="strict")
        try:
            tree = ast.parse(source, filename=str(file_path))
        except SyntaxError:
            if "workflows" in file_path.parts:
                tree = compile(source, str(file_path), "exec", flags=ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            else:
                raise
    except UnicodeDecodeError as exc:
        return set(), False, f"UnicodeDecodeError:{exc.reason}"
    except SyntaxError as exc:
        return set(), False, f"SyntaxError:{exc.lineno}:{exc.msg}"
    except OSError as exc:
        return set(), False, f"OSError:{exc}"

    imports: set[str] = set()
    uses_dynamic = False
    is_pkg = file_path.name == "__init__.py"
    pkg_parts = own_module.split(".") if (own_module and is_pkg) else (own_module.split(".")[:-1] if own_module else [])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level > 0:
                trim = max(0, len(pkg_parts) - (node.level - 1))
                prefix = ".".join(pkg_parts[:trim])
                resolved = f"{prefix}.{base}".strip(".") if base else prefix
            else:
                resolved = base
            if resolved:
                imports.add(resolved)
                for alias in node.names:
                    if alias.name != "*":
                        imports.add(f"{resolved}.{alias.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in {"__import__", "exec"}:
                uses_dynamic = True
            elif isinstance(func, ast.Attribute) and func.attr == "import_module":
                uses_dynamic = True
    return imports, uses_dynamic, None


def build_import_graph(
    root: Path,
    *,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Build or load a content-hash-validated Python import graph with atomic cache writes."""
    py_files: list[Path] = []
    for folder in ("src", "tests", "scripts"):
        target = root / folder
        if target.is_dir():
            for path in sorted(target.rglob("*.py")):
                if "__pycache__" in path.parts or path.is_symlink():
                    continue
                py_files.append(path)

    hasher = hashlib.sha256()
    hasher.update(f"{IMPORT_CACHE_VERSION}:{AFFECTED_POLICY_VERSION}:{sys.version_info[:3]}:".encode("utf-8"))
    for path in py_files:
        rel = str(path.relative_to(root)).replace("\\", "/")
        digest = sha256_file(path)
        hasher.update(f"{rel}:{digest}\n".encode("utf-8"))
    # Include repo configuration files in cache invalidation key.
    for cfg_rel in ("pyproject.toml", "setup.py", "config/default.json"):
        cfg_path = root / cfg_rel
        if cfg_path.is_file() and not cfg_path.is_symlink():
            hasher.update(f"CFG:{cfg_rel}:{sha256_file(cfg_path)}\n".encode("utf-8"))
    cache_key = hasher.hexdigest()

    cdir = cache_dir if cache_dir is not None else _default_cache_dir(root)
    cache_file = cdir / "import_graph.json"
    cache_warning: str | None = None
    if use_cache and cache_file.is_file():
        try:
            cached = safe_json_loads(cache_file.read_text(encoding="utf-8"))
            if not isinstance(cached, dict):
                cache_warning = "cache_corrupt_rebuilt:root_not_object"
            elif cached.get("cache_key") == cache_key and cached.get("version") == IMPORT_CACHE_VERSION:
                cached["cache_hit"] = True
                cached["cache_warning"] = None
                return cached
        except (json.JSONDecodeError, ValueError, OSError, UnicodeDecodeError) as exc:
            cache_warning = f"cache_corrupt_rebuilt:{type(exc).__name__}:{exc}"

    module_to_file: dict[str, str] = {}
    file_to_imports: dict[str, list[str]] = {}
    dynamic_import_files: list[str] = []
    parse_errors: dict[str, str] = {}

    for path in py_files:
        rel = str(path.relative_to(root)).replace("\\", "/")
        mod = _module_name_for_path(rel)
        if mod:
            module_to_file[mod] = rel
        imports, uses_dynamic, err = _extract_imports(path, mod)
        if err:
            parse_errors[rel] = err
        if uses_dynamic:
            dynamic_import_files.append(rel)
        file_to_imports[rel] = sorted(imports)

    reverse_deps: dict[str, set[str]] = {rel: set() for rel in file_to_imports}
    for rel, imports in file_to_imports.items():
        for imp in imports:
            candidate = imp
            while candidate:
                target_rel = module_to_file.get(candidate)
                if target_rel and target_rel != rel:
                    reverse_deps[target_rel].add(rel)
                    break
                if "." not in candidate:
                    break
                candidate = candidate.rsplit(".", 1)[0]

    payload: dict[str, Any] = {
        "version": IMPORT_CACHE_VERSION,
        "policy_version": AFFECTED_POLICY_VERSION,
        "cache_key": cache_key,
        "cache_hit": False,
        "cache_warning": cache_warning,
        "file_count": len(py_files),
        "dynamic_import_files": sorted(dynamic_import_files),
        "parse_errors": parse_errors,
        "reverse_deps": {k: sorted(v) for k, v in sorted(reverse_deps.items())},
    }
    if use_cache:
        _atomic_write_json(cache_file, payload)
    return payload


def _is_test_file(rel: str) -> bool:
    name = Path(rel).name
    return rel.startswith("tests/") and name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _is_strict_doc_file(rel: str) -> bool:
    """Strict allowlist — NEVER treats arbitrary .txt, .csv, JSON, or data files as docs."""
    posix = rel.replace("\\", "/")
    name = Path(posix).name
    if posix.startswith(("data/", "config/", "manifests/", "benchmarks/", "src/", "tests/", "scripts/", "rust/", ".github/")):
        return False
    if name.lower().startswith("requirements"):
        return False
    if posix.startswith("docs/") and name.lower().endswith((".md", ".rst")):
        return True
    if "/" not in posix and name.lower().endswith((".md", ".rst", ".cff")):
        return True
    if posix in {"LICENSE", "CONTRIBUTING.md", "CHANGELOG.md", "README.md"}:
        return True
    return False


def _is_broad_trigger(rel: str) -> bool:
    posix = rel.replace("\\", "/")
    name = Path(posix).name
    if posix in {
        "pyproject.toml",
        "setup.py",
        "MANIFEST.in",
        "SHA256SUMS.txt",
        "src/amde/__init__.py",
        "src/amde/v7/__init__.py",
        "src/amde/v7/native.py",
        "src/amde/_native_runtime.py",
        "src/amde/core/contracts.py",
        "src/amde/arena/registry.py",
        "tests/support.py",
    }:
        return True
    if name == "conftest.py" or name.lower().startswith("requirements"):
        return True
    if posix.startswith((".github/workflows/", "rust/", "config/", "manifests/", "data/")):
        return True
    if posix.endswith((".csv", ".parquet", ".pt", ".pth", ".safetensors", ".so", ".pyd", ".dll")):
        return True
    return False


def select_affected_tests(
    root: Path,
    changed_files: list[str],
    *,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Conservatively map changed files to affected tests and Risk Levels 0-4.

    Safety rule: whenever AST import analysis has insufficient confidence (dynamic imports,
    native/config/data/conftest/support, unmapped source files, parse errors), escalate
    conservatively to Level 3 or Level 4 including manifest verification.
    """
    def _norm_rel(p: str) -> str:
        s = p.strip().replace("\\", "/")
        while s.startswith("./"):
            s = s[2:]
        return s

    normalized = sorted({_norm_rel(f) for f in changed_files if _norm_rel(f)})
    if not normalized:
        return {
            "ok": True,
            "policy_version": AFFECTED_POLICY_VERSION,
            "changed_files": [],
            "risk_level": 0,
            "level_reason": "no_changed_files",
            "direct_unit_tests": [],
            "transitive_unit_tests": [],
            "integration_tests": [],
            "recommended_commands": [],
            "recommended_argv": [],
            "cache_hit": None,
            "cache_warning": None,
        }

    broad_triggers = [f for f in normalized if _is_broad_trigger(f)]
    if all(_is_strict_doc_file(f) for f in normalized) and not broad_triggers:
        return {
            "ok": True,
            "policy_version": AFFECTED_POLICY_VERSION,
            "changed_files": normalized,
            "risk_level": 0,
            "level_reason": "strict_docs_only_allowlist",
            "broad_triggers": [],
            "direct_unit_tests": [],
            "transitive_unit_tests": [],
            "integration_tests": [],
            "recommended_commands": [],
            "recommended_argv": [],
            "cache_hit": None,
            "cache_warning": None,
        }

    graph = build_import_graph(root, cache_dir=cache_dir, use_cache=use_cache)
    reverse_deps: dict[str, list[str]] = graph["reverse_deps"]
    dynamic_files = set(graph.get("dynamic_import_files", []))
    parse_errors = graph.get("parse_errors", {})

    direct_unit: set[str] = set()
    transitive_unit: set[str] = set()
    integration: set[str] = set()
    unmapped_code_files: list[str] = []
    dynamic_hits: list[str] = []

    all_tests = [rel for rel in reverse_deps.keys() if _is_test_file(rel)]
    for rel in normalized:
        if _is_strict_doc_file(rel):
            continue
        if rel in dynamic_files:
            dynamic_hits.append(rel)
        if rel.startswith("scripts/quota_ops/") or rel in {
            "docs/quota-ops/ENGINEERING_LEDGER.json",
            ".agents/skills/aim-ultra-quota-ops/SKILL.md",
        }:
            if "tests/unit/test_quota_ops.py" in all_tests:
                direct_unit.add("tests/unit/test_quota_ops.py")
            continue
        if _is_test_file(rel):
            (integration if rel.startswith("tests/integration/") else direct_unit).add(rel)
            continue

        depth1 = set(reverse_deps.get(rel, []))
        local_direct = 0
        local_trans = 0
        local_int = 0
        for dep in depth1:
            if _is_test_file(dep):
                if dep.startswith("tests/integration/"):
                    integration.add(dep)
                    local_int += 1
                else:
                    direct_unit.add(dep)
                    local_direct += 1

        seen = {rel} | depth1
        frontier = list(depth1)
        while frontier:
            cur = frontier.pop()
            for nxt in reverse_deps.get(cur, []):
                if nxt in seen:
                    continue
                seen.add(nxt)
                if _is_test_file(nxt):
                    if nxt.startswith("tests/integration/"):
                        integration.add(nxt)
                        local_int += 1
                    else:
                        transitive_unit.add(nxt)
                        local_trans += 1
                else:
                    frontier.append(nxt)

        # Filename convention match.
        stem = Path(rel).stem
        if stem and stem != "__init__":
            expected = f"test_{stem}.py"
            for t in all_tests:
                if Path(t).name == expected and t not in direct_unit:
                    if t.startswith("tests/integration/"):
                        integration.add(t)
                        local_int += 1
                    else:
                        direct_unit.add(t)
                        local_direct += 1

        # Track unmapped non-doc production/config/script files per file (not globally!).
        if (local_direct + local_trans + local_int) == 0 or (rel.startswith("src/") and rel not in reverse_deps):
            unmapped_code_files.append(rel)

    transitive_unit -= direct_unit

    has_research_manifest = (root / "scripts" / "aim_ultra" / "verify_research_manifest.py").is_file()
    manifest_argv = (
        ["python", "scripts/aim_ultra/verify_research_manifest.py"]
        if has_research_manifest
        else ["python", "scripts/verify_manifest.py"]
    )

    if broad_triggers or dynamic_hits or parse_errors or any(f.startswith("src/") for f in unmapped_code_files):
        risk_level = 4
        reasons = []
        if broad_triggers:
            reasons.append(f"broad_trigger:{','.join(broad_triggers[:4])}")
        if dynamic_hits:
            reasons.append(f"dynamic_import:{','.join(dynamic_hits[:4])}")
        if parse_errors:
            reasons.append(f"ast_parse_errors:{len(parse_errors)}")
        if unmapped_code_files:
            reasons.append(f"unmapped_code:{','.join(unmapped_code_files[:4])}")
        reason = ";".join(reasons)
    elif unmapped_code_files:
        risk_level = 3
        reason = f"unmapped_non_doc_conservative_escalation:{','.join(unmapped_code_files[:4])}"
    elif integration:
        risk_level = 3 if len(integration) >= 3 or len(transitive_unit) >= 5 else 2
        reason = "affected_integration_and_unit_tests"
    elif transitive_unit:
        risk_level = 2
        reason = "transitive_reverse_import_dependents"
    elif direct_unit:
        risk_level = 1
        reason = "direct_unit_tests_only"
    else:
        risk_level = 3
        reason = "insufficient_confidence_escalation"

    selected_unit = sorted(direct_unit | transitive_unit)
    selected_int = sorted(integration)
    recommended_argv: list[list[str]] = []
    if risk_level == 4:
        # Level 4 ALWAYS runs manifest verification and full suite without --skip-manifest.
        recommended_argv.append(list(manifest_argv))
        recommended_argv.append(["python", "scripts/run_full_test_suite.py"])
    elif risk_level == 3 and not selected_unit and not selected_int:
        recommended_argv.append(list(manifest_argv))
        recommended_argv.append(["python", "scripts/run_unit_tests.py"])
    else:
        if selected_unit:
            recommended_argv.append(["python", "-m", "unittest", *selected_unit])
        if selected_int:
            recommended_argv.append(["python", "-m", "unittest", *selected_int])
    commands = [shlex.join(argv) for argv in recommended_argv]

    return {
        "ok": True,
        "policy_version": AFFECTED_POLICY_VERSION,
        "changed_files": normalized,
        "risk_level": risk_level,
        "level_reason": reason,
        "broad_triggers": broad_triggers,
        "dynamic_import_hits": dynamic_hits,
        "unmapped_files": unmapped_code_files,
        "direct_unit_tests": sorted(direct_unit),
        "transitive_unit_tests": sorted(transitive_unit),
        "integration_tests": selected_int,
        "recommended_commands": commands,
        "recommended_argv": recommended_argv,
        "cache_hit": graph["cache_hit"],
        "cache_key": graph["cache_key"][:16],
        "cache_warning": graph.get("cache_warning"),
        "parse_errors": parse_errors,
    }


_UNITTEST_RAN_RE = re.compile(r"^Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s\s*$", re.M)
_UNITTEST_GATE_RE = re.compile(
    r"UNIT_GATE\s+tests=(\d+)\s+failures=(\d+)\s+errors=(\d+)\s+skipped=(\d+)\s+elapsed=([0-9.]+)s"
)
_UNITTEST_FAIL_RE = re.compile(r"^(?:FAIL|ERROR):\s+(.+)$", re.M)
_UNITTEST_STAT_RE = re.compile(r"\b(failures|errors|skipped)=(\d+)\b")
_PYTEST_SUMMARY_RE = re.compile(r"=+\s*([0-9a-zA-Z ,._-]+?)\s+in\s+([0-9.]+)s\s*=+")
_PYTEST_COUNT_RE = re.compile(r"\b(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed)\b")
_PYTEST_FAIL_RE = re.compile(r"^(?:FAILED|ERROR)\s+(\S+)", re.M)
_CARGO_SUMMARY_RE = re.compile(
    r"test result:\s+(\w+)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;"
)
_CARGO_FAIL_RE = re.compile(r"^test\s+(\S+)\s+\.\.\.\s+FAILED$", re.M)
_CRASH_RE = re.compile(
    r"(fatal python error:|segmentation fault|core dumped|\baborted\b|thread '.+' panicked at|\binternalerror\b|error collecting|no tests ran|\binterrupted:|traceback \(most recent call last\):)",
    re.I,
)


def _classify_failure(text: str) -> str:
    """Contextual failure classifier using explicit token boundaries (avoids substring false hits)."""
    lower = text.lower()
    if re.search(r"(\bresource_exhausted\b|\bquota exceeded\b|\brate limit\b|\bhttp 429\b|permission_denied \(code 403\))", lower):
        return "quota"
    if re.search(r"\b(timeoutexpired|timed out|deadline exceeded)\b", lower):
        return "timeout"
    if re.search(r"\b(modulenotfounderror|importerror|no module named|cannot find crate)\b", lower):
        return "dependency"
    if re.search(r"\b(filenotfounderror|permissionerror|oserror|segmentation fault|fatal python error|no vulkan|link\.exe)\b", lower):
        return "environment"
    if re.search(r"(\bjsondecodeerror\b|\bchecksum mismatch\b|\bsha-256 mismatch\b|\bschema error\b|\bcontamination\b|\bnan\b|(?<![a-z0-9_])-?inf(?![a-z0-9_]))", lower):
        return "data"
    if re.search(r"(\bassertionerror\b|\bpanicked at\b|\btraceback\b|\bfail:|\berror:|\bfailed\b)", lower):
        return "code"
    return "unknown"


def summarize_test_log(path: Path, *, exit_code: int | None = None) -> dict[str, Any]:
    """Fail-closed test log parser for unittest, pytest, and cargo logs.

    Invariants:
    - Non-zero exit_code ALWAYS fails (even if log contains OK).
    - Zero tests executed is INCONCLUSIVE (never PASS).
    - All 4 summary families are inspected independently; mixed/multiple summaries fail or mark INCONCLUSIVE.
    - Orphan FAIL:/ERROR:/FAILED lines with zero counted failures fail.
    - Post-summary crashes (segfault, fatal error, panic, collection error) ALWAYS fail.
    """
    if path.is_symlink():
        return {"ok": False, "status": "FAILED", "error": f"symlink_rejected:{path}"}
    if not path.is_file():
        return {"ok": False, "status": "FAILED", "error": f"log_not_found:{path}"}

    content = path.read_text(encoding="utf-8", errors="replace")
    passed = 0
    failed = 0
    errors = 0
    skipped = 0
    elapsed: float | None = None
    failed_ids: list[str] = []
    reasons: list[str] = []
    summary_families: list[str] = []
    summary_count = 0

    gate_matches = list(_UNITTEST_GATE_RE.finditer(content))
    ran_matches = list(_UNITTEST_RAN_RE.finditer(content))
    pytest_matches = list(_PYTEST_SUMMARY_RE.finditer(content))
    cargo_matches = list(_CARGO_SUMMARY_RE.finditer(content))

    gate_records: list[tuple[int, int, int, int, float]] = []
    if gate_matches:
        summary_families.append("unittest_gate")
        summary_count += len(gate_matches)
        for gm in gate_matches:
            total = int(gm.group(1))
            f_i, e_i, s_i = int(gm.group(2)), int(gm.group(3)), int(gm.group(4))
            g_elapsed = float(gm.group(5))
            gate_records.append((total, f_i, e_i, s_i, g_elapsed))
        failed_ids.extend(m.group(1).strip() for m in _UNITTEST_FAIL_RE.finditer(content))

    if pytest_matches:
        summary_families.append("pytest")
        summary_count += len(pytest_matches)
        for pm in pytest_matches:
            elapsed = float(pm.group(2))
            for count_s, label in _PYTEST_COUNT_RE.findall(pm.group(1)):
                c = int(count_s)
                if label == "passed":
                    passed += c
                elif label == "failed":
                    failed += c
                elif label.startswith("error"):
                    errors += c
                elif label == "skipped":
                    skipped += c
        failed_ids.extend(m.group(1).strip() for m in _PYTEST_FAIL_RE.finditer(content))

    if cargo_matches:
        summary_families.append("cargo")
        summary_count += len(cargo_matches)
        for cm in cargo_matches:
            status_tok = cm.group(1).lower()
            passed += int(cm.group(2))
            failed += int(cm.group(3))
            skipped += int(cm.group(4))
            if status_tok != "ok":
                failed = max(failed, 1)
                reasons.append(f"cargo_status:{status_tok}")
        failed_ids.extend(m.group(1).strip() for m in _CARGO_FAIL_RE.finditer(content))

    ran_records: list[tuple[int, int, int, int, bool, float]] = []
    if ran_matches:
        summary_families.append("unittest_ran")
        summary_count += len(ran_matches)
        for idx, rm in enumerate(ran_matches):
            total = int(rm.group(1))
            r_elapsed = float(rm.group(2))
            next_start = ran_matches[idx + 1].start() if idx + 1 < len(ran_matches) else len(content)
            tail = content[rm.end() : next_start]
            failed_m = re.search(r"^\s*FAILED\b[^\n]*", tail, re.M)
            ok_m = re.search(r"^\s*OK\b[^\n]*", tail, re.M) if not failed_m else None
            if failed_m:
                stats = {k: int(v) for k, v in _UNITTEST_STAT_RE.findall(failed_m.group(0))}
                f_i = stats.get("failures", 0)
                e_i = stats.get("errors", 0)
                s_i = stats.get("skipped", 0)
                if f_i == 0 and e_i == 0:
                    f_i = 1
                ran_records.append((total, f_i, e_i, s_i, True, r_elapsed))
            elif ok_m:
                stats = {k: int(v) for k, v in _UNITTEST_STAT_RE.findall(ok_m.group(0))}
                s_i = stats.get("skipped", 0)
                ran_records.append((total, 0, 0, s_i, True, r_elapsed))
            else:
                ran_records.append((total, 0, 0, 0, False, r_elapsed))
                reasons.append("unittest_missing_ok_or_failed_verdict")
        for m in _UNITTEST_FAIL_RE.finditer(content):
            val = m.group(1).strip()
            if val not in failed_ids:
                failed_ids.append(val)

    # Note: unittest runs via run_unit_tests.py legitimately emit BOTH unittest_ran AND UNIT_GATE.
    non_pair_families = set(summary_families)
    is_normal_unittest_pair = non_pair_families == {"unittest_gate", "unittest_ran"}
    if is_normal_unittest_pair and len(gate_records) == 1 and len(ran_records) == 1:
        g_total, g_f, g_e, g_s, g_elapsed = gate_records[0]
        r_total, r_f, r_e, r_s, r_has_verdict, r_elapsed = ran_records[0]
        elapsed = r_elapsed if r_elapsed is not None else g_elapsed
        if r_has_verdict and (g_total, g_f, g_e, g_s) != (r_total, r_f, r_e, r_s):
            reasons.append(
                f"conflicting_unittest_pair_counts:gate=({g_total},{g_f},{g_e},{g_s})!=ran=({r_total},{r_f},{r_e},{r_s})"
            )
            failed += max(g_f, r_f)
            errors += max(g_e, r_e)
            skipped += max(g_s, r_s)
            g_passed = max(0, g_total - g_f - g_e - g_s)
            r_passed = max(0, r_total - r_f - r_e - r_s)
            passed += min(g_passed, r_passed)
        else:
            failed += g_f
            errors += g_e
            skipped += g_s
            passed += max(0, g_total - g_f - g_e - g_s)
    else:
        for total, f_i, e_i, s_i, g_elapsed in gate_records:
            elapsed = g_elapsed
            passed += max(0, total - f_i - e_i - s_i)
            failed += f_i
            errors += e_i
            skipped += s_i
        for total, f_i, e_i, s_i, r_has_verdict, r_elapsed in ran_records:
            elapsed = r_elapsed
            if r_has_verdict:
                passed += max(0, total - f_i - e_i - s_i)
                failed += f_i
                errors += e_i
                skipped += s_i

    # Also catch orphan failure markers when no summary family matched or counted zero failures.
    if not failed_ids:
        for pat in (_UNITTEST_FAIL_RE, _PYTEST_FAIL_RE, _CARGO_FAIL_RE):
            failed_ids.extend(m.group(1).strip() for m in pat.finditer(content))
    if failed_ids and failed == 0 and errors == 0:
        reasons.append(f"orphan_failure_markers:{len(failed_ids)}")

    if len(non_pair_families) > 1 and not is_normal_unittest_pair:
        reasons.append(f"mixed_summary_families:{','.join(sorted(non_pair_families))}")
    elif summary_count > 1 and not is_normal_unittest_pair:
        reasons.append(f"multiple_summaries:{summary_count}")
    elif is_normal_unittest_pair and (len(gate_matches) > 1 or len(ran_matches) > 1):
        reasons.append(f"multiple_summaries:{summary_count}")

    fmt = "+".join(summary_families) if summary_families else "unknown"

    crash_matches = list(_CRASH_RE.finditer(content))
    has_severe_crash = False
    has_no_tests_ran = False
    for cm in crash_matches:
        tok = cm.group(0)
        reasons.append(f"crash_or_collection_indicator:{tok[:80]}")
        if "no tests ran" in tok.lower():
            has_no_tests_ran = True
        else:
            has_severe_crash = True

    if exit_code is not None and (not _is_strict_int(exit_code)):
        reasons.append(f"invalid_exit_code:{exit_code!r}")
    elif exit_code is not None and exit_code != 0:
        reasons.append(f"nonzero_exit_code:{exit_code}")

    total_seen = passed + failed + errors + skipped
    if (
        failed > 0
        or errors > 0
        or bool(failed_ids)
        or (exit_code is not None and exit_code != 0)
        or has_severe_crash
    ):
        status = "FAILED"
        ok = False
    elif (
        fmt == "unknown"
        or total_seen == 0
        or (passed == 0 and skipped == 0)
        or has_no_tests_ran
        or any(
            r.startswith(
                (
                    "unittest_missing",
                    "multiple_summaries",
                    "mixed_summary_families",
                    "invalid_exit_code",
                    "conflicting_unittest_pair_counts",
                )
            )
            for r in reasons
        )
    ):
        status = "INCONCLUSIVE"
        ok = False
        if total_seen == 0:
            reasons.append("zero_tests_executed")
        if fmt == "unknown":
            reasons.append("unrecognized_log_format")
    else:
        status = "PASS"
        ok = True

    classification = "none" if ok else _classify_failure(content)
    error_lines = [
        line.strip()[:240]
        for line in content.splitlines()
        if re.search(r"(AssertionError|Error:|FAIL:|ERROR:|FAILED |panicked at|TimeoutExpired|Fatal Python error|Segmentation fault)", line)
    ][:8]

    return {
        "ok": ok,
        "status": status,
        "format": fmt,
        "exit_code": exit_code,
        "summary_count": summary_count,
        "log_path": str(path),
        "log_sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "elapsed_seconds": elapsed,
        "failed_ids": failed_ids[:20],
        "reasons": reasons,
        "classification": classification,
        "error_highlights": error_lines,
    }


def route_task(
    *,
    task_type: str,
    files_count: int = 1,
    independent_slices: int = 1,
    quota_mode: str = "unknown",
    quota_source: str = "unavailable",
    has_security_or_concurrency: bool = False,
) -> dict[str, Any]:
    """Deterministic Tier A/B/C/D router enforcing strict input & quota-source rules."""
    if not isinstance(task_type, str) or not task_type.strip():
        return {"ok": False, "error": "task_type_must_be_non_empty_string"}
    if not _is_strict_int(files_count) or files_count < 0:
        return {"ok": False, "error": f"invalid_files_count:{files_count!r}"}
    if not _is_strict_int(independent_slices) or independent_slices < 0:
        return {"ok": False, "error": f"invalid_independent_slices:{independent_slices!r}"}
    if not isinstance(has_security_or_concurrency, bool):
        return {"ok": False, "error": "has_security_or_concurrency_must_be_bool"}

    t = task_type.strip().lower()
    q = quota_mode.strip().lower() if isinstance(quota_mode, str) else ""
    qs = quota_source.strip().lower() if isinstance(quota_source, str) else ""
    if q not in _VALID_QUOTA_MODES:
        return {"ok": False, "error": f"invalid_quota_mode:{quota_mode!r}"}
    if qs not in _VALID_QUOTA_SOURCES:
        return {"ok": False, "error": f"invalid_quota_source:{quota_source!r}"}
    if q in {"high", "moderate", "low"} and qs not in _OBSERVED_QUOTA_SOURCES:
        return {
            "ok": False,
            "error": f"observed_quota_mode_requires_observed_source:mode={q},source={qs}",
        }

    # Conservative lock whenever quota is unknown, unavailable, or reset is unconfirmed.
    quota_unconfirmed = q == "unknown" or qs in {"unavailable", "reset_expected_unconfirmed"}

    if t in _TIER_D_TASKS and not has_security_or_concurrency:
        return {
            "ok": True,
            "task_type": t,
            "tier": "D",
            "recommended_model": VERIFIED_MODELS["tier_d_deterministic"],
            "planner_model": None,
            "worker_model": None,
            "execution_pattern": "local_script",
            "concurrency": 0,
            "swarm_justified": False,
            "escalation_triggers": ["unexpected_script_failure", "semantic_ambiguity"],
            "quota_mode": q,
            "quota_source": qs,
            "note": "Zero LLM calls; execute deterministically via scripts/quota_ops or canonical repo script.",
        }

    if t in _TIER_A_TASKS or has_security_or_concurrency:
        swarm_ok = (not quota_unconfirmed) and q == "high" and independent_slices >= 2 and files_count >= 2
        workers = min(independent_slices, 3) + 1 if swarm_ok else 1
        return {
            "ok": True,
            "task_type": t,
            "tier": "A",
            "recommended_model": VERIFIED_MODELS["tier_a_principal"],
            "alternate_model": VERIFIED_MODELS["tier_a_alt_frontier"],
            "planner_model": VERIFIED_MODELS["tier_a_principal"],
            "worker_model": VERIFIED_MODELS["tier_a_principal"],
            "execution_pattern": "swarm_with_verifier" if swarm_ok else "single_principal",
            "concurrency": workers,
            "swarm_justified": swarm_ok,
            "escalation_triggers": ["cross_subsystem_conflict", "failed_verification_gate"],
            "quota_mode": q,
            "quota_source": qs,
            "note": "Preserve Helium XHigh for critical architecture/security/correctness; never downgrade.",
        }

    if t in _TIER_C_TASKS:
        bulk_model = (
            VERIFIED_MODELS["tier_c_workflow_bulk"]
            if (not quota_unconfirmed and independent_slices >= 4)
            else VERIFIED_MODELS["tier_c_workflow_default"]
        )
        concurrency = 1 if (quota_unconfirmed or q == "low") else max(1, min(independent_slices, 4))
        return {
            "ok": True,
            "task_type": t,
            "tier": "C",
            "recommended_model": bulk_model,
            "planner_model": None,
            "worker_model": bulk_model,
            "execution_pattern": "run_workflow_parallel" if concurrency >= 2 else "single_lightweight_subagent",
            "concurrency": concurrency,
            "swarm_justified": False,
            "escalation_triggers": ["anomaly_detected", "ambiguous_invariant", "security_risk"],
            "quota_mode": q,
            "quota_source": qs,
            "note": "Use run_workflow with flash/flash_lite; escalate anomalies only to Tier A.",
        }

    if t in _TIER_B_TASKS:
        if quota_unconfirmed or q == "low":
            return {
                "ok": True,
                "task_type": t,
                "tier": "B",
                "recommended_model": VERIFIED_MODELS["tier_b_executor"],
                "planner_model": None,
                "worker_model": VERIFIED_MODELS["tier_b_executor"],
                "execution_pattern": "single_bounded_agent",
                "concurrency": 1,
                "swarm_justified": False,
                "escalation_triggers": ["repeated_failure", "architecture_change_needed", "invariant_violation"],
                "quota_mode": q,
                "quota_source": qs,
                "note": "Conservative single-agent mode (quota low/unknown/unconfirmed).",
            }
        # Never spawn Swarm purely for docs_update.
        swarm_ok = t != "docs_update" and q == "high" and independent_slices >= 2 and files_count >= 3
        if swarm_ok:
            workers = min(independent_slices, 3) + 1
            pattern = "swarm_isolated_worktrees_with_verifier"
            planner_model = VERIFIED_MODELS["tier_a_principal"]
            worker_model = VERIFIED_MODELS["tier_b_executor"]
            rec_model = VERIFIED_MODELS["tier_a_principal"]
        elif files_count >= 2 and t != "docs_update":
            workers = 2
            pattern = "orchestrator_plus_executor"
            planner_model = "Gemini Neon (High)"
            worker_model = VERIFIED_MODELS["tier_b_executor"]
            rec_model = VERIFIED_MODELS["tier_b_orchestrator"]
        else:
            workers = 1
            pattern = "single_executor"
            planner_model = None
            worker_model = VERIFIED_MODELS["tier_b_executor"]
            rec_model = VERIFIED_MODELS["tier_b_executor"]
        return {
            "ok": True,
            "task_type": t,
            "tier": "B",
            "recommended_model": rec_model,
            "planner_model": planner_model,
            "worker_model": worker_model,
            "execution_pattern": pattern,
            "concurrency": workers,
            "swarm_justified": swarm_ok,
            "escalation_triggers": ["executor_blocked", "scope_expansion", "unexpected_regression"],
            "quota_mode": q,
            "quota_source": qs,
            "note": "Only verified presets used (no Orchestrator Helium preset exists). Escalate subtle defects to Helium XHigh.",
        }

    return {
        "ok": False,
        "error": f"unknown_task_type:{t}",
        "valid_task_types": sorted(_TIER_A_TASKS | _TIER_B_TASKS | _TIER_C_TASKS | _TIER_D_TASKS),
    }


def verify_cache_key(
    *,
    namespace: str,
    inputs: list[Path],
    config_json: str = "{}",
    version: str = "1",
    cache_dir: Path | None = None,
    record_status: str | None = None,
) -> dict[str, Any]:
    """Compute a versioned canonical SHA-256 cache key with atomic store writes."""
    try:
        config_obj = safe_json_loads(config_json)
    except (json.JSONDecodeError, ValueError) as exc:
        return {"ok": False, "error": f"invalid_config_json:{exc}"}

    file_hashes: dict[str, str] = {}
    missing: list[str] = []
    for p in sorted(inputs, key=lambda item: str(item)):
        if p.is_symlink() or not p.is_file():
            missing.append(str(p))
            continue
        file_hashes[str(p).replace("\\", "/")] = sha256_file(p)
    if missing:
        return {"ok": False, "error": "missing_or_unsafe_cache_inputs", "missing": missing}

    cache_key = canonical_json_sha256(
        {
            "schema_version": SCHEMA_VERSION,
            "namespace": namespace,
            "version": version,
            "python": list(sys.version_info[:3]),
            "config": config_obj,
            "files": file_hashes,
        }
    )

    cdir = cache_dir if cache_dir is not None else _default_cache_dir(REPO_ROOT)
    store_path = cdir / "artifact_cache.json"
    store: dict[str, Any] = {}
    cache_warning: str | None = None
    if store_path.is_file():
        try:
            loaded = safe_json_loads(store_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                store = loaded
            else:
                cache_warning = "cache_store_not_object_reset"
        except (json.JSONDecodeError, ValueError, OSError, UnicodeDecodeError) as exc:
            cache_warning = f"cache_store_corrupt_reset:{type(exc).__name__}:{exc}"

    ns_bucket = store.setdefault(namespace, {})
    if not isinstance(ns_bucket, dict):
        ns_bucket = {}
        store[namespace] = ns_bucket
    existing = ns_bucket.get(cache_key)
    hit = existing is not None

    if record_status is not None:
        ns_bucket[cache_key] = {
            "status": record_status,
            "version": version,
            "input_count": len(file_hashes),
        }
        _atomic_write_json(store_path, store)

    return {
        "ok": True,
        "namespace": namespace,
        "cache_key": cache_key,
        "cache_hit": hit,
        "cache_warning": cache_warning,
        "cached_entry": existing,
        "store_path": str(store_path),
        "recorded": record_status is not None,
    }


_REQUIRED_LEDGER_FIELDS = frozenset(
    {
        "entry_id",
        "timestamp_utc",
        "workload_id",
        "tier",
        "model_or_tool",
        "worker_count",
        "context_strategy",
        "status",
        "verification_evidence",
        "defects_found",
        "rework_count",
        "elapsed_seconds",
        "quota_source",
        "quota_before",
        "quota_after",
    }
)


def _is_valid_iso_tz(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    norm = value.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError:
        return False
    return dt.tzinfo is not None


def _find_symlink_component(path: Path) -> Path | None:
    if path.is_absolute():
        cur = Path(path.anchor) if path.anchor else Path("/")
        if cur.is_symlink():
            return cur
        parts = path.parts[1:]
    elif path.drive:
        cur = Path(path.drive)
        if cur.is_symlink():
            return cur
        parts = path.parts[1:]
    else:
        cur = Path(".")
        parts = path.parts
    for part in parts:
        if part in ("", "."):
            continue
        cur = cur / part
        if cur.is_symlink():
            return cur
    if path.is_symlink():
        return path
    return None


def validate_ledger(
    path: Path,
    *,
    repo_root: Path | None = None,
    require_log_evidence: bool = False,
    max_bytes: int = 32 * 1024 * 1024,
) -> dict[str, Any]:
    """Strictly validate quota-efficiency ledger integrity and anti-fabrication rules."""
    sym_hit = _find_symlink_component(path)
    if sym_hit is not None:
        err = f"symlink_rejected:{sym_hit}"
        return {"ok": False, "ledger_path": str(path), "error": err, "errors": [err]}
    if not path.is_file():
        err = f"ledger_not_found:{path}"
        return {"ok": False, "ledger_path": str(path), "error": err, "errors": [err]}
    try:
        size = path.stat().st_size
        if size > max_bytes:
            err = f"ledger_too_large:{size}>{max_bytes}"
            return {"ok": False, "ledger_path": str(path), "error": err, "errors": [err]}
        ledger = safe_json_loads(path.read_text(encoding="utf-8", errors="strict"))
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError, OSError) as exc:
        err = f"invalid_ledger_json:{exc}"
        return {"ok": False, "ledger_path": str(path), "error": err, "errors": [err]}

    errors: list[str] = []
    if not isinstance(ledger, dict):
        err = "ledger_root_must_be_object"
        return {"ok": False, "ledger_path": str(path), "error": err, "errors": [err]}
    if ledger.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unexpected_schema_version:{ledger.get('schema_version')}")
    entries = ledger.get("entries")
    if not isinstance(entries, list):
        errs = errors + ["entries_must_be_list"]
        return {"ok": False, "ledger_path": str(path), "error": errs[0], "errors": errs}

    seen_ids: set[str] = set()
    root_resolved = (repo_root or REPO_ROOT).resolve()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"entry_{idx}:not_object")
            continue
        missing = sorted(_REQUIRED_LEDGER_FIELDS - set(entry.keys()))
        if missing:
            errors.append(f"entry_{idx}:missing_fields:{','.join(missing)}")
            continue
        eid = entry["entry_id"]
        if not isinstance(eid, str) or not eid.strip():
            errors.append(f"entry_{idx}:invalid_entry_id")
            continue
        if eid in seen_ids:
            errors.append(f"entry_{idx}:duplicate_entry_id:{eid}")
        seen_ids.add(eid)

        if not _is_valid_iso_tz(entry["timestamp_utc"]):
            errors.append(f"{eid}:invalid_timestamp_utc:{entry['timestamp_utc']!r}")
        if not isinstance(entry["workload_id"], str) or not entry["workload_id"].strip():
            errors.append(f"{eid}:invalid_workload_id")
        if not isinstance(entry["model_or_tool"], str) or not entry["model_or_tool"].strip():
            errors.append(f"{eid}:invalid_model_or_tool")
        if not isinstance(entry["context_strategy"], str) or not entry["context_strategy"].strip():
            errors.append(f"{eid}:invalid_context_strategy")
        if entry["tier"] not in {"A", "B", "C", "D"}:
            errors.append(f"{eid}:invalid_tier:{entry['tier']!r}")
        if entry["status"] not in _VALID_LEDGER_STATUSES:
            errors.append(f"{eid}:invalid_status:{entry['status']!r}")
        for int_field in ("worker_count", "defects_found", "rework_count"):
            val = entry[int_field]
            if not _is_strict_int(val) or val < 0:
                errors.append(f"{eid}:invalid_{int_field}:{val!r}")
        el = entry["elapsed_seconds"]
        if not _is_strict_number(el) or not math.isfinite(el) or el < 0:
            errors.append(f"{eid}:invalid_elapsed_seconds:{el!r}")

        qs = entry["quota_source"]
        qb, qa = entry["quota_before"], entry["quota_after"]
        if qs in {"unavailable", "reset_expected_unconfirmed"}:
            if qb is not None or qa is not None:
                errors.append(f"{eid}:fabricated_quota_with_source_{qs}")
        elif qs in _OBSERVED_QUOTA_SOURCES:
            if qb is None or qa is None:
                errors.append(f"{eid}:observed_quota_missing_before_or_after")
            elif not (_is_strict_number(qb) and math.isfinite(qb) and qb >= 0 and _is_strict_number(qa) and math.isfinite(qa) and qa >= 0):
                errors.append(f"{eid}:invalid_observed_quota_values")
        else:
            errors.append(f"{eid}:invalid_quota_source:{qs!r}")

        if entry["status"] == "PASS" and not (isinstance(entry["verification_evidence"], str) and entry["verification_evidence"].strip()):
            errors.append(f"{eid}:pass_missing_verification_evidence")

        log_path_str = entry.get("log_path")
        log_sha = entry.get("log_sha256")
        if require_log_evidence and (not log_path_str or not log_sha):
            errors.append(f"{eid}:missing_required_log_evidence")
        if (log_path_str is None) != (log_sha is None):
            errors.append(f"{eid}:log_path_and_log_sha256_must_both_be_set_or_null")
        if log_path_str is not None and log_sha is not None:
            if not isinstance(log_sha, str) or not _HEX64_RE.match(log_sha):
                errors.append(f"{eid}:invalid_log_sha256_hex:{log_sha!r}")
            elif not isinstance(log_path_str, str) or not log_path_str.strip() or Path(log_path_str).is_absolute():
                errors.append(f"{eid}:invalid_or_external_log_path:{log_path_str!r}")
            else:
                norm_rel = log_path_str.replace("\\", "/")
                parts = [p for p in norm_rel.split("/") if p]
                if ".." in parts:
                    errors.append(f"{eid}:log_path_traversal:{log_path_str!r}")
                else:
                    cur = root_resolved
                    sym_escape = False
                    for part in parts:
                        cur = cur / part
                        if cur.is_symlink():
                            sym_escape = True
                            break
                    if sym_escape:
                        errors.append(f"{eid}:log_path_symlink_rejected:{log_path_str!r}")
                    else:
                        lp = (root_resolved / log_path_str).resolve(strict=False)
                        try:
                            lp.relative_to(root_resolved)
                        except ValueError:
                            errors.append(f"{eid}:log_path_escapes_root:{log_path_str!r}")
                        else:
                            if not lp.is_file():
                                errors.append(f"{eid}:log_file_missing:{log_path_str!r}")
                            else:
                                actual = sha256_file(lp)
                                if actual.lower() != log_sha.lower():
                                    errors.append(f"{eid}:log_sha256_mismatch:{log_path_str}")

    comparisons = ledger.get("comparisons", [])
    if not isinstance(comparisons, list):
        errors.append("comparisons_must_be_list")
    else:
        for idx, comp in enumerate(comparisons):
            if not isinstance(comp, dict):
                errors.append(f"comparison_{idx}:not_object")
                continue
            if comp.get("equivalent_workload") is not True:
                errors.append(f"comparison_{idx}:equivalent_workload_must_be_true")
            b_id = comp.get("baseline_entry_id")
            c_id = comp.get("candidate_entry_id")
            if b_id not in seen_ids or c_id not in seen_ids:
                errors.append(f"comparison_{idx}:unknown_entry_id_reference")
            elif b_id == c_id:
                errors.append(f"comparison_{idx}:self_comparison_rejected:{b_id}")

    return {
        "ok": not errors,
        "ledger_path": str(path),
        "entry_count": len(entries),
        "comparison_count": len(comparisons) if isinstance(comparisons, list) else 0,
        "errors": errors,
    }


def _parse_kv_directions(raw: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in raw:
        if "=" not in item:
            raise ValueError(f"Expected metric=higher|lower, got: {item}")
        key, val = item.split("=", 1)
        result[key.strip()] = val.strip().lower()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_git = sub.add_parser("git-state", help="Inspect git repository state and host resources")
    p_git.add_argument("--root", type=Path, default=REPO_ROOT)
    p_git.add_argument("--base", default=None, help="Optional base git ref for diff --name-only")

    p_aff = sub.add_parser("affected-tests", help="Conservative AST + fallback test selector (Levels 0-4)")
    p_aff.add_argument("--root", type=Path, default=REPO_ROOT)
    p_aff.add_argument("--files", nargs="*", default=None, help="Explicit changed file paths (use -- before paths)")
    p_aff.add_argument("--base", default=None, help="Include git diff vs base ref when --files omitted")
    p_aff.add_argument("--cache-dir", type=Path, default=None)
    p_aff.add_argument("--no-cache", action="store_true")

    p_log = sub.add_parser("summarize-test-log", help="Fail-closed unittest/pytest/cargo test log parser")
    p_log.add_argument("log_path", type=Path)
    p_log.add_argument("--exit-code", type=int, default=None)

    p_route = sub.add_parser("route", help="Deterministic Tier A/B/C/D task routing")
    p_route.add_argument("--task-type", required=True)
    p_route.add_argument("--files-count", type=int, default=1)
    p_route.add_argument("--independent-slices", type=int, default=1)
    p_route.add_argument("--quota-mode", default="unknown")
    p_route.add_argument("--quota-source", default="unavailable")
    p_route.add_argument("--security-or-concurrency", action="store_true")

    p_cache = sub.add_parser("verify-cache-key", help="Check/record content-hashed cache key")
    p_cache.add_argument("--namespace", required=True)
    p_cache.add_argument("--inputs", nargs="+", type=Path, required=True)
    p_cache.add_argument("--config-json", default="{}")
    p_cache.add_argument("--version", default="1")
    p_cache.add_argument("--cache-dir", type=Path, default=None)
    p_cache.add_argument("--record-status", default=None)

    p_ledger = sub.add_parser("validate-ledger", help="Validate engineering ledger JSON")
    p_ledger.add_argument("ledger_path", type=Path)
    p_ledger.add_argument("--root", type=Path, default=REPO_ROOT)
    p_ledger.add_argument("--require-log-evidence", action="store_true")

    p_ds = sub.add_parser("inspect-dataset", help="Validate CSV/JSONL schema, dedup, license, overlap")
    p_ds.add_argument("dataset_path", type=Path)
    p_ds.add_argument("--format", dest="fmt", default=None, choices=["csv", "jsonl", "ndjson"])
    p_ds.add_argument("--required-columns", nargs="*", default=None)
    p_ds.add_argument("--eval-file", type=Path, default=None)
    p_ds.add_argument("--metadata", type=Path, default=None)
    p_ds.add_argument("--group-column", default=None)
    p_ds.add_argument("--timestamp-column", default=None)

    p_ckpt = sub.add_parser("inspect-checkpoint", help="Safe metadata/header checkpoint inspection")
    p_ckpt.add_argument("checkpoint_path", type=Path)

    p_tlog = sub.add_parser("summarize-training-log", help="Summarize JSONL or text training log")
    p_tlog.add_argument("log_path", type=Path)
    p_tlog.add_argument("--metric-key", default="eval_loss")
    p_tlog.add_argument("--metric-direction", default="lower", choices=["lower", "higher"])

    p_bench = sub.add_parser("compare-benchmarks", help="Compare baseline vs candidate JSON metrics")
    p_bench.add_argument("baseline", type=Path)
    p_bench.add_argument("candidate", type=Path)
    p_bench.add_argument("--metric", action="append", required=True, help="key=higher|lower")
    p_bench.add_argument("--relative-tolerance", type=float, default=0.01)
    p_bench.add_argument("--min-replicates", type=int, default=3)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "git-state":
        result = get_git_state(args.root, args.base)
    elif args.command == "affected-tests":
        if args.files is not None:
            changed = args.files
        else:
            state = get_git_state(args.root, args.base)
            if not state.get("ok"):
                print(json.dumps(state, indent=2, sort_keys=True))
                return 2
            changed = state["changed_files"]
        result = select_affected_tests(
            args.root,
            changed,
            cache_dir=args.cache_dir,
            use_cache=not args.no_cache,
        )
    elif args.command == "summarize-test-log":
        result = summarize_test_log(args.log_path, exit_code=args.exit_code)
    elif args.command == "route":
        result = route_task(
            task_type=args.task_type,
            files_count=args.files_count,
            independent_slices=args.independent_slices,
            quota_mode=args.quota_mode,
            quota_source=args.quota_source,
            has_security_or_concurrency=args.security_or_concurrency,
        )
    elif args.command == "verify-cache-key":
        result = verify_cache_key(
            namespace=args.namespace,
            inputs=args.inputs,
            config_json=args.config_json,
            version=args.version,
            cache_dir=args.cache_dir,
            record_status=args.record_status,
        )
    elif args.command == "validate-ledger":
        result = validate_ledger(
            args.ledger_path,
            repo_root=args.root,
            require_log_evidence=args.require_log_evidence,
        )
    elif args.command == "inspect-dataset":
        result = inspect_dataset(
            args.dataset_path,
            fmt=args.fmt,
            required_columns=args.required_columns,
            eval_path=args.eval_file,
            metadata_path=args.metadata,
            group_column=args.group_column,
            timestamp_column=args.timestamp_column,
        )
    elif args.command == "inspect-checkpoint":
        result = inspect_checkpoint(args.checkpoint_path)
    elif args.command == "summarize-training-log":
        result = summarize_training_log(
            args.log_path,
            metric_key=args.metric_key,
            metric_direction=args.metric_direction,
        )
    elif args.command == "compare-benchmarks":
        try:
            directions = _parse_kv_directions(args.metric)
        except ValueError as exc:
            result = {"ok": False, "error": str(exc)}
        else:
            result = compare_benchmarks(
                args.baseline,
                args.candidate,
                directions=directions,
                relative_tolerance=args.relative_tolerance,
                min_replicates=args.min_replicates,
            )
    else:
        parser.error(f"Unhandled command: {args.command}")
        return 2

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
