#!/usr/bin/env python3
"""Deterministic Security, Unsafe-Call & Supply-Chain Audit for AMDE V7.5/V8 (stdlib only).

Checks:
1. AST scan of `src/amde_v75` and `src/amde_v8` for banned unsafe patterns
   (`eval`, `exec`, `pickle.load(s)`, `yaml.load` without SafeLoader, `subprocess(..., shell=True)`).
2. Secret-pattern scan of `src/amde_v75` and `src/amde_v8`.
3. Standards-compliant CycloneDX 1.5 JSON SBOM generation with:
   - `metadata.tools` and root `metadata.component` hashes (when `--wheel-path` is given)
   - runtime dependency graph (`dependencies`) derived from installed package `Requires-Dist`
   - license normalization (`License-Expression` / `License`)
   - build/audit tool exclusion (`--exclude-build-tools`) so release SBOMs stay clean
   - opt-in Cargo.lock inclusion (`--include-cargo-lock`) so pure-Python wheel SBOMs do not
     misrepresent unshipped legacy Rust crates as wheel runtime dependencies.
4. Live vulnerability scanner ingestion (`--pip-audit-json`, `--cargo-audit-json`) — NEVER
   reports clean `PASS` when live scanner reports contain advisories, and NEVER claims CVE
   verification passed when scanners were not executed.
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
from typing import Any
import uuid

try:
    import tomllib as _tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:
    try:
        import tomli as _tomllib  # type: ignore[import-not-found,no-redef]
    except ModuleNotFoundError:
        _tomllib = None  # type: ignore[assignment]

AUDIT_SCRIPT_VERSION = "1.3.0"

_SECRET_PATTERNS = (
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

DEFAULT_EXCLUDED_BUILD_TOOLS: frozenset[str] = frozenset({
    "pip",
    "setuptools",
    "wheel",
    "build",
    "pyproject-hooks",
    "pip-audit",
    "pip-api",
    "pip-requirements-parser",
    "cyclonedx-python-lib",
    "cyclonedx-bom",
    "boolean-py",
    "license-expression",
    "packageurl-python",
    "py-serializable",
    "sortedcontainers",
    "defusedxml",
    "cachecontrol",
    "msgpack",
    "tomli-w",
    "jsonschema",
    "jsonschema-specifications",
    "referencing",
    "rpds-py",
    "attrs",
    "fqdn",
    "isoduration",
    "uri-template",
    "webcolors",
    "arrow",
    "rich",
    "markdown-it-py",
    "mdurl",
    "pygments",
    "requests",
    "urllib3",
    "certifi",
    "charset-normalizer",
    "idna",
    "rfc3339-validator",
    "rfc3986-validator",
    "rfc3987-syntax",
    "jsonpointer",
    "packaging",
    "pytest",
    "pluggy",
    "iniconfig",
    "ruff",
    "coverage",
    "sigstore",
})


def _norm_pkg(raw_name: str) -> str:
    return re.sub(r"[-_.]+", "-", raw_name).lower().strip()


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_ast_unsafe_calls(root: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for sub in ("src/amde_v75", "src/amde_v8"):
        base = root / sub
        if not base.is_dir():
            continue
        for py in sorted(base.rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            rel = py.relative_to(root).as_posix()
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in ("eval", "exec"):
                    findings.append({"file": rel, "line": node.lineno, "rule": f"banned_builtin_{fn.id}"})
                elif isinstance(fn, ast.Attribute):
                    if isinstance(fn.value, ast.Name) and fn.value.id == "pickle" and fn.attr in ("load", "loads"):
                        findings.append({"file": rel, "line": node.lineno, "rule": f"banned_pickle_{fn.attr}"})
                    if isinstance(fn.value, ast.Name) and fn.value.id == "yaml" and fn.attr == "load":
                        findings.append({"file": rel, "line": node.lineno, "rule": "banned_yaml_load"})
                    if fn.attr in ("run", "Popen", "call", "check_output", "check_call"):
                        for kw in node.keywords:
                            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                findings.append({"file": rel, "line": node.lineno, "rule": "banned_shell_true"})
    return findings


def scan_secrets(root: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for sub in ("src/amde_v75", "src/amde_v8"):
        base = root / sub
        if not base.is_dir():
            continue
        for py in sorted(base.rglob("*.py")):
            rel = py.relative_to(root).as_posix()
            txt = py.read_text(encoding="utf-8", errors="ignore")
            for label, pat in _SECRET_PATTERNS:
                if pat.search(txt):
                    findings.append({"file": rel, "rule": label})
    return findings


def _parse_cargo_lock_packages(text: str) -> list[dict[str, str]]:
    """Parse Cargo.lock `[[package]]` entries on Python 3.10+ with or without tomllib/tomli."""
    if _tomllib is not None:
        data = _tomllib.loads(text)
        return [
            {
                "type": "library",
                "name": str(pkg.get("name", "")),
                "version": str(pkg.get("version", "")),
                "ecosystem": "crates.io",
            }
            for pkg in data.get("package", [])
        ]
    packages: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line == "[[package]]":
            if cur.get("name"):
                packages.append({
                    "type": "library",
                    "name": cur["name"],
                    "version": cur.get("version", ""),
                    "ecosystem": "crates.io",
                })
            cur = {}
        elif line.startswith("name = ") or line.startswith("version = "):
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip().strip('"')
    if cur.get("name"):
        packages.append({
            "type": "library",
            "name": cur["name"],
            "version": cur.get("version", ""),
            "ecosystem": "crates.io",
        })
    return packages


def _dist_license_entry(dist: importlib.metadata.Distribution) -> list[dict[str, Any]]:
    meta = dist.metadata
    if meta is None:
        return []
    expr = (meta.get("License-Expression") or "").strip()
    if expr:
        return [{"expression": expr}]
    lic_raw = (meta.get("License") or "").strip()
    if lic_raw:
        first = lic_raw.splitlines()[0].strip()[:80]
        if first and first.upper() not in ("UNKNOWN", "NONE"):
            return [{"license": {"name": first}}]
    for cls in meta.get_all("Classifier") or []:
        if cls.startswith("License :: "):
            parts = [p.strip() for p in cls.split("::") if p.strip()]
            if parts:
                return [{"license": {"name": parts[-1][:80]}}]
    return []


def _extract_req_names(dist: importlib.metadata.Distribution) -> list[str]:
    """Extract base (unconditional/installed) requirement package names from Requires-Dist."""
    req_names: list[str] = []
    for raw in dist.requires or []:
        req_s = raw.strip()
        if not req_s:
            continue
        # Skip optional-extra-gated requirements (`; extra == "..."`)
        if ";" in req_s:
            main_part, marker = req_s.split(";", 1)
            if "extra" in marker:
                continue
        else:
            main_part = req_s
        m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", main_part)
        if m:
            req_names.append(_norm_pkg(m.group(1)))
    return req_names


def _read_app_version(root: Path) -> str:
    try:
        return importlib.metadata.version("amde-automl")
    except importlib.metadata.PackageNotFoundError:
        pass
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        txt = pyproject.read_text(encoding="utf-8")
        if _tomllib is not None:
            return str(_tomllib.loads(txt).get("project", {}).get("version", "8.0.1"))
        m = re.search(r'^\s*version\s*=\s*"([^"]+)"', txt, flags=re.MULTILINE)
        if m:
            return m.group(1)
    return "8.0.1"


def build_sbom(
    root: Path,
    *,
    wheel_path: Path | None = None,
    include_cargo_locks: bool = False,
    cargo_lock_paths: tuple[str, ...] = ("rust/amde_v75_core/Cargo.lock",),
    exclude_build_tools: bool = False,
    extra_excludes: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Build a standards-compliant CycloneDX 1.5 JSON SBOM (stdlib only)."""
    components: list[dict[str, Any]] = []
    seen_refs: set[str] = set()
    name_to_ref: dict[str, str] = {}
    raw_reqs: dict[str, list[str]] = {}
    hard_excluded = extra_excludes
    build_excluded = DEFAULT_EXCLUDED_BUILD_TOOLS if exclude_build_tools else frozenset()

    app_ver = _read_app_version(root)
    app_ref = f"pkg:pypi/amde-automl@{app_ver}"
    name_to_ref["amde-automl"] = app_ref

    dists = sorted(
        importlib.metadata.distributions(),
        key=lambda d: ((d.metadata.get("Name") or "").lower() if d.metadata is not None else "", d.version or ""),
    )
    records: list[tuple[importlib.metadata.Distribution, str, str, str, str]] = []
    norm_to_reqs: dict[str, list[str]] = {}
    installed_norms: set[str] = set()
    for dist in dists:
        if dist.metadata is None:
            continue
        raw_name = (dist.metadata.get("Name") or "").strip()
        ver = (dist.version or "").strip()
        if not raw_name or not ver:
            continue
        norm = _norm_pkg(raw_name)
        if norm in hard_excluded:
            continue
        bom_ref = f"pkg:pypi/{norm}@{ver}"
        reqs = _extract_req_names(dist)
        norm_to_reqs[norm] = reqs
        installed_norms.add(norm)
        records.append((dist, raw_name, norm, ver, bom_ref))

    # Compute runtime-reachable packages when excluding build/audit tools so genuine
    # transitive runtime dependencies (e.g. packaging via matplotlib, requests/urllib3
    # via openml/minio, setuptools via torch) are NEVER silently dropped from the SBOM.
    runtime_retained: set[str] = set()
    if exclude_build_tools:
        seeds = [n for n in installed_norms if n not in build_excluded or n == "amde-automl"]
        stack = list(seeds)
        reachable = set(seeds)
        while stack:
            cur = stack.pop()
            for req in norm_to_reqs.get(cur, ()):
                if req in installed_norms and req not in reachable:
                    reachable.add(req)
                    stack.append(req)
        runtime_retained = reachable & build_excluded
        effective_excluded = build_excluded - runtime_retained
    else:
        effective_excluded = frozenset()

    for dist, raw_name, norm, ver, bom_ref in records:
        if norm in effective_excluded:
            continue
        raw_reqs[bom_ref] = norm_to_reqs.get(norm, [])
        if norm == "amde-automl":
            # Root component lives under metadata.component; still keep its dependency list.
            name_to_ref[norm] = bom_ref
            continue
        if bom_ref in seen_refs:
            continue
        seen_refs.add(bom_ref)
        name_to_ref[norm] = bom_ref
        props = [
            {"name": "amde:ecosystem", "value": "pypi"},
            {"name": "amde:scope", "value": "runtime"},
        ]
        if norm in runtime_retained:
            props.append({"name": "amde:retained_from_build_list", "value": "runtime_required"})
        comp: dict[str, Any] = {
            "type": "library",
            "bom-ref": bom_ref,
            "name": raw_name,
            "version": ver,
            "purl": bom_ref,
            "properties": props,
        }
        lics = _dist_license_entry(dist)
        if lics:
            comp["licenses"] = lics
        components.append(comp)

    if include_cargo_locks:
        for lock_rel in cargo_lock_paths:
            cargo_lock = root / lock_rel
            if not cargo_lock.is_file():
                continue
            for pkg in _parse_cargo_lock_packages(cargo_lock.read_text(encoding="utf-8")):
                name = pkg["name"]
                ver = pkg["version"]
                if not name or not ver:
                    continue
                bom_ref = f"pkg:cargo/{name}@{ver}"
                if bom_ref in seen_refs:
                    continue
                seen_refs.add(bom_ref)
                components.append({
                    "type": "library",
                    "bom-ref": bom_ref,
                    "name": name,
                    "version": ver,
                    "purl": bom_ref,
                    "properties": [
                        {"name": "amde:ecosystem", "value": "crates.io"},
                        {"name": "amde:lockfile", "value": lock_rel},
                    ],
                })

    components.sort(key=lambda c: c["bom-ref"])

    dependencies: list[dict[str, Any]] = []
    for ref in sorted({app_ref, *(c["bom-ref"] for c in components)}):
        if ref not in raw_reqs:
            continue
        deps = sorted({name_to_ref[req] for req in raw_reqs[ref] if req in name_to_ref and name_to_ref[req] != ref})
        dependencies.append({"ref": ref, "dependsOn": deps})

    root_component: dict[str, Any] = {
        "type": "application",
        "bom-ref": app_ref,
        "name": "amde-automl",
        "version": app_ver,
        "purl": app_ref,
        "licenses": [{"expression": "MIT"}],
    }
    if wheel_path is not None and wheel_path.is_file():
        root_component["hashes"] = [{"alg": "SHA-256", "content": _sha256_file(wheel_path)}]

    digest_seed = "|".join(c["bom-ref"] for c in components)
    wheel_hash_seed = root_component.get("hashes", [{}])[0].get("content", "")
    serial = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/sbom/{app_ver}/{wheel_hash_seed}/{digest_seed}')}"
    return {
        "$schema": "http://cyclonedx.org/schema/bom-1.5.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "tools": [
                {
                    "vendor": "AMDE",
                    "name": "security_supply_chain_audit.py",
                    "version": AUDIT_SCRIPT_VERSION,
                }
            ],
            "component": root_component,
        },
        "components": components,
        "dependencies": dependencies,
    }


def _parse_pip_audit_report(path: Path) -> tuple[list[dict[str, Any]], int, str]:
    """Parse live pip-audit JSON report -> (advisories, packages_scanned, scanner_status)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    deps = data.get("dependencies")
    if not isinstance(deps, list):
        raise ValueError(f"Invalid pip-audit JSON format in {path}: missing 'dependencies' list")
    advisories: list[dict[str, Any]] = []
    for dep in deps:
        if not isinstance(dep, dict):
            continue
        for v in dep.get("vulns", []) or []:
            advisories.append({
                "ecosystem": "pypi",
                "package": str(dep.get("name", "")),
                "version": str(dep.get("version", "")),
                "id": str(v.get("id", "")),
                "fix_versions": list(v.get("fix_versions", []) or []),
                "aliases": list(v.get("aliases", []) or []),
            })
    status = "ADVISORIES_FOUND" if advisories else "CLEAN"
    return advisories, len(deps), status


def _parse_cargo_audit_report(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Parse live cargo-audit --json report -> (advisories, scanner_status)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    advisories: list[dict[str, Any]] = []
    vuln_list = (data.get("vulnerabilities") or {}).get("list") or []
    for entry in vuln_list:
        adv = entry.get("advisory") or {}
        pkg = entry.get("package") or {}
        advisories.append({
            "ecosystem": "crates.io",
            "package": str(pkg.get("name", "")),
            "version": str(pkg.get("version", "")),
            "id": str(adv.get("id", "")),
            "kind": "vulnerability",
            "patched": list((entry.get("versions") or {}).get("patched", []) or []),
        })
    warnings_map = data.get("warnings") or {}
    for w_kind, items in warnings_map.items():
        if not isinstance(items, list):
            continue
        for entry in items:
            adv = entry.get("advisory") or {}
            pkg = entry.get("package") or {}
            advisories.append({
                "ecosystem": "crates.io",
                "package": str(pkg.get("name", "")),
                "version": str(pkg.get("version", "")),
                "id": str(adv.get("id", "")),
                "kind": str(w_kind),
            })
    has_vuln = any(a.get("kind") == "vulnerability" for a in advisories)
    status = "ADVISORIES_FOUND" if has_vuln else ("WARNINGS_FOUND" if advisories else "CLEAN")
    return advisories, status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--sbom-out", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--wheel-path", type=Path, default=None)
    parser.add_argument("--pip-audit-json", type=Path, default=None)
    parser.add_argument("--cargo-audit-json", type=Path, action="append", default=[])
    parser.add_argument("--include-cargo-lock", action="store_true", default=False)
    parser.add_argument("--exclude-build-tools", action="store_true", default=False)
    parser.add_argument("--signing-status", type=str, default="UNSIGNED_SHA256_VERIFIED_ONLY")
    parser.add_argument("--strict-advisories", action="store_true", default=False)
    args = parser.parse_args(argv)

    root = args.repo_root.resolve()
    unsafe = scan_ast_unsafe_calls(root)
    secrets = scan_secrets(root)
    sbom = build_sbom(
        root,
        wheel_path=args.wheel_path.resolve() if args.wheel_path else None,
        include_cargo_locks=bool(args.include_cargo_lock),
        exclude_build_tools=bool(args.exclude_build_tools),
    )

    live_pip_advisories: list[dict[str, Any]] = []
    pip_packages_scanned: int | None = None
    pip_scanner_state = "AVAILABLE" if shutil.which("pip-audit") else "TOOL_NOT_INSTALLED_CVE_SCAN_PENDING"
    if args.pip_audit_json is not None:
        if not args.pip_audit_json.is_file():
            raise SystemExit(f"--pip-audit-json file not found: {args.pip_audit_json}")
        live_pip_advisories, pip_packages_scanned, pip_scanner_state = _parse_pip_audit_report(args.pip_audit_json)

    live_cargo_advisories: list[dict[str, Any]] = []
    cargo_scanner_state = "AVAILABLE" if shutil.which("cargo-audit") else "TOOL_NOT_INSTALLED_CVE_SCAN_PENDING"
    cargo_states: list[str] = []
    for cpath in args.cargo_audit_json:
        if not cpath.is_file():
            raise SystemExit(f"--cargo-audit-json file not found: {cpath}")
        advs, st = _parse_cargo_audit_report(cpath)
        live_cargo_advisories.extend(advs)
        cargo_states.append(st)
    if cargo_states:
        if "ADVISORIES_FOUND" in cargo_states:
            cargo_scanner_state = "ADVISORIES_FOUND"
        elif "WARNINGS_FOUND" in cargo_states:
            cargo_scanner_state = "WARNINGS_FOUND"
        else:
            cargo_scanner_state = "CLEAN"

    live_cargo_vulns = [a for a in live_cargo_advisories if a.get("kind") == "vulnerability"]
    has_code_fail = bool(unsafe or secrets)
    has_live_vulns = bool(live_pip_advisories or live_cargo_vulns)
    has_cargo_warnings = any(a.get("kind") != "vulnerability" for a in live_cargo_advisories)

    if has_code_fail or (args.strict_advisories and has_live_vulns):
        overall_status = "FAIL"
    elif has_live_vulns or has_cargo_warnings:
        overall_status = "PASS_WITH_ADVISORIES"
    else:
        overall_status = "PASS"

    report: dict[str, Any] = {
        "schema": "amde-v8-security-supply-chain/1.2.0",
        "scanner_script_version": AUDIT_SCRIPT_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "status": overall_status,
        "profile_decisions": {
            "core_classic": "FAIL" if has_code_fail else "PASS",
            "aim": "FAIL" if has_code_fail else "PASS",
            "full_optional_providers": (
                "FAIL"
                if has_code_fail or (args.strict_advisories and has_live_vulns)
                else ("PASS_WITH_ADVISORIES" if has_live_vulns else "PASS")
            ),
        },
        "ast_unsafe_findings": unsafe,
        "secret_findings": secrets,
        "sbom_components_count": len(sbom["components"]),
        "sbom_dependencies_count": len(sbom.get("dependencies", [])),
        "sbom_excludes_build_tools": bool(args.exclude_build_tools),
        "sbom_includes_cargo_lock": bool(args.include_cargo_lock),
        "live_pip_audit_packages_scanned": pip_packages_scanned,
        "live_pip_audit_advisories": live_pip_advisories,
        "live_cargo_audit_advisories": live_cargo_advisories,
        "live_scanner_inputs_used": {
            "pip_audit_json": str(args.pip_audit_json) if args.pip_audit_json else None,
            "cargo_audit_json": [str(p) for p in args.cargo_audit_json],
        },
        "external_cve_scanners": {
            "pip-audit": pip_scanner_state,
            "cargo-audit": cargo_scanner_state,
        },
        "signing_status": args.signing_status,
    }
    if args.sbom_out:
        args.sbom_out.parent.mkdir(parents=True, exist_ok=True)
        args.sbom_out.write_text(json.dumps(sbom, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if overall_status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
