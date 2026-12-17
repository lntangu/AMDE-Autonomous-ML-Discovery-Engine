"""Build, inspect, and security-qualify GC2 per-entrant Linux containers (fail-closed when Docker unavailable)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from amde.arena.gc2.protocol import build_hardened_docker_resource_flags
from amde.arena.gc2.runner import _stage_container_inputs, stage_minimal_runtime_payload

ENTRANTS: list[dict[str, Any]] = [
    {
        "entrant_id": "autogluon_tabular",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.autogluon_tabular",
        "python": "3.11-slim-bookworm",
        "pins": ["autogluon.tabular==1.6.3", "torch==2.6.0+cpu", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "Pure offline OSS presets; TabPFN-3 excluded from Main Track parity.",
    },
    {
        "entrant_id": "flaml_automl",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.flaml_automl",
        "python": "3.12-slim-bookworm",
        "pins": ["flaml[automl]==2.8.0", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "Pure CPU offline execution verified.",
    },
    {
        "entrant_id": "h2o_automl_oss",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.h2o_automl_oss",
        "python": "3.11-slim-bookworm",
        "pins": ["h2o==3.46.0.12", "openjdk-17-jre-headless", "libgomp1"],
        "requires_jvm": True,
        "offline_notes": "Strictly pinned to classic Apache-2.0 OSS release (<3.48).",
    },
    {
        "entrant_id": "lightautoml",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.lightautoml",
        "python": "3.11-slim-bookworm",
        "pins": ["lightautoml==0.4.2", "torch==2.6.0+cpu", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "CPU-only execution (`gpu_ids=None`).",
    },
    {
        "entrant_id": "mljar_supervised",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.mljar_supervised",
        "python": "3.12-slim-bookworm",
        "pins": ["mljar-supervised==1.4.1", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "Outputs strictly isolated under /tmp.",
    },
    {
        "entrant_id": "fedot_automl",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.fedot_automl",
        "python": "3.11-slim-bookworm",
        "pins": ["fedot==0.7.5", "pandas>=2.0,<3.0", "setuptools>=68,<82", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "Pandas <3.0 avoids DataFrame.applymap removal; setuptools <82 preserves pkg_resources.",
    },
    {
        "entrant_id": "tpot2_automl",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.tpot2_automl",
        "python": "3.12-slim-bookworm",
        "pins": ["tpot==1.1.0", "scikit-learn>=1.5,<1.7", "setuptools>=68,<82", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "Scikit-learn <1.7 preserves PassiveAggressiveClassifier; setuptools <82 preserves stopit.",
    },
    {
        "entrant_id": "pycaret_core",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.pycaret_core",
        "python": "3.12-slim-bookworm",
        "pins": ["pycaret-core==3.5.0", "six>=1.16", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "six>=1.16 required by transitive mljar-scikit-plot import.",
    },
    {
        "entrant_id": "bluecast_automl",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.bluecast_automl",
        "python": "3.12-slim-bookworm",
        "pins": ["bluecast==1.6.4", "MPLBACKEND=Agg", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "Headless Agg matplotlib backend + .fit() entrypoint avoids GUI epoll deadlock.",
    },
    {
        "entrant_id": "amde_v7_1_automl",
        "track": "main_complete_automl",
        "dockerfile": "Dockerfile.amde_v7_1_automl",
        "python": "3.12-slim-bookworm",
        "pins": ["amde-automl==7.1.1", "amde-v7-native==7.1.1", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "Subject to identical container resource caps, mounts, and quotas as external entrants.",
    },
    {
        "entrant_id": "tabicl_v2",
        "track": "track_b_tabular_foundation_models",
        "dockerfile": "Dockerfile.tabicl_v2",
        "python": "3.11-slim-bookworm",
        "pins": ["tabicl==2.2.1", "torch==2.6.0+cpu", "pandas>=2.0,<3.1", "HF_HUB_OFFLINE=1", "libgomp1"],
        "requires_jvm": False,
        "offline_notes": "Track B only. Requires pre-staged Hugging Face checkpoint bundle under offline mode.",
    },
]

FORBIDDEN_SECRET_PATTERNS = ("GITHUB_TOKEN", "PYPI_TOKEN", "CLOUDFLARE_", "AWS_SECRET", "HF_TOKEN=", "BEGIN PRIVATE KEY")

DEFAULT_DOCKER_RUN_FLAGS = build_hardened_docker_resource_flags("small")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_runsc_version() -> str | None:
    if shutil.which("runsc") is None:
        return None
    try:
        proc = subprocess.run(["runsc", "--version"], check=False, capture_output=True, text=True, timeout=8)
        if proc.returncode == 0:
            return (proc.stdout or proc.stderr or "").strip().splitlines()[0]
    except (subprocess.SubprocessError, OSError):
        return None
    return None


def _probe_docker() -> tuple[bool, str, bool]:
    if shutil.which("docker") is None:
        return False, "docker CLI binary not found on PATH", False
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{json .Runtimes}}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return False, f"docker info probe failed: {type(exc).__name__}: {exc}", False

    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip().splitlines()
        detail = msg[-1] if msg else f"exit code {proc.returncode}"
        return False, detail, False

    has_runsc = "runsc" in (proc.stdout or "").lower()
    return True, "docker daemon reachable", has_runsc


def validate_dockerfile_security(dockerfile_path: Path) -> list[str]:
    text = dockerfile_path.read_text(encoding="utf-8")
    issues: list[str] = []
    if "USER 10001:10001" not in text:
        issues.append("Missing non-root USER 10001:10001")
    for pat in FORBIDDEN_SECRET_PATTERNS:
        if pat in text:
            issues.append(f"Forbidden secret pattern detected: {pat}")
    if "FROM python:3." not in text:
        issues.append("Base image must use explicit pinned python:3.x tag")
    return issues


_ISOLATION_PROBE_PY = """
import json, os, socket
from pathlib import Path

assert os.getuid() == 10001 and os.getgid() == 10001, f"bad uid/gid: {os.getuid()}:{os.getgid()}"
net_blocked = False
try:
    socket.getaddrinfo("pypi.org", 443)
except OSError:
    net_blocked = True
assert net_blocked, "network must be disabled under --network=none"

ro_root = False
try:
    Path("/gc2_ro_probe.txt").write_text("x", encoding="utf-8")
except OSError:
    ro_root = True
assert ro_root, "root filesystem must be read-only"

ro_payload = False
try:
    Path("/opt/amde/probe.txt").write_text("x", encoding="utf-8")
except OSError:
    ro_payload = True
assert ro_payload, "/opt/amde payload mount must be read-only"

forbidden = [
    "/opt/amde/.git",
    "/opt/amde/.env",
    "/opt/amde/docs",
    "/opt/amde/tests",
    "/opt/amde/src/amde/arena/gc2/runner.py",
    "/input/y_test.json",
]
leaked = [p for p in forbidden if Path(p).exists()]
assert not leaked, f"forbidden paths present in container: {leaked}"

Path("/output/isolation_probe.json").write_text(
    json.dumps({
        "non_root": True,
        "network_none": net_blocked,
        "read_only_root": ro_root,
        "no_host_secrets": True,
        "runtime_payload_isolated": True,
        "writable_output_mount": True,
        "missing_y_test_contract": True,
    }),
    encoding="utf-8",
)
print("ISOLATION_PROBE_OK")
""".strip()

_RESOURCE_PROBE_PY = """
import json, os, subprocess, time
from pathlib import Path

threads_ok = all(
    os.environ.get(k) == "4"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
)

noexec_sh = Path("/tmp/gc2_noexec_probe.sh")
noexec_sh.write_text("#!/bin/sh\\necho SHOULD_NOT_EXEC\\n", encoding="utf-8")
os.chmod(noexec_sh, 0o755)
noexec_enforced = False
try:
    subprocess.run([str(noexec_sh)], check=True, timeout=5)
except (PermissionError, OSError):
    noexec_enforced = True
finally:
    noexec_sh.unlink(missing_ok=True)

procs = []
pids_limit_enforced = False
pid_error = None
try:
    for _ in range(320):
        p = subprocess.Popen(["/bin/sleep", "2"])
        procs.append(p)
except (BlockingIOError, PermissionError, OSError) as exc:
    pids_limit_enforced = 1 <= len(procs) < 300
    pid_error = f"{type(exc).__name__}:{exc}"
finally:
    for p in procs:
        try:
            p.terminate()
        except OSError:
            pass
    for p in procs:
        try:
            p.wait(timeout=2)
        except Exception:
            try:
                p.kill()
            except OSError:
                pass

Path("/output/resource_probe.json").write_text(
    json.dumps({
        "cpu_thread_env_enforced": threads_ok,
        "tmpfs_noexec_enforced": noexec_enforced,
        "pids_limit_enforced": pids_limit_enforced,
        "pids_spawned_before_limit": len(procs),
        "pid_error": pid_error,
    }),
    encoding="utf-8",
)
print("RESOURCE_PROBE_OK")
""".strip()

_AMDE_ORIGIN_PROBE_PY = """
import json
from pathlib import Path
import amde
import amde.wrapper
import amde.v6
import amde.v6._algir_native
import amde.v6.backends
import amde.arena.gc2.adapters

native_info = amde.v6.backends.native_backend_info()
data = {
    "amde_file": getattr(amde, "__file__", None),
    "amde_path": list(getattr(amde, "__path__", [])),
    "amde_v6_path": list(getattr(amde.v6, "__path__", [])),
    "amde_wrapper_file": getattr(amde.wrapper, "__file__", None),
    "native_ext_file": getattr(amde.v6._algir_native, "__file__", None),
    "native_backend_info": native_info,
    "gc2_adapters_file": getattr(amde.arena.gc2.adapters, "__file__", None),
}
Path("/output/module_origins.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

assert str(data["amde_file"]).startswith("/opt/amde/src/amde/"), data["amde_file"]
assert any("site-packages" in p for p in data["amde_path"]), data["amde_path"]
assert "site-packages" in str(data["amde_wrapper_file"]), data["amde_wrapper_file"]
assert "site-packages" in str(data["native_ext_file"]), data["native_ext_file"]
assert native_info.get("available") is True and native_info.get("provider") == "cpython_ext", native_info
assert str(data["gc2_adapters_file"]).startswith("/opt/amde/src/amde/arena/gc2/"), data["gc2_adapters_file"]
print("MODULE_ORIGINS_OK")
""".strip()


def _qualify_Built_Image(
    spec: dict[str, Any],
    *,
    tag: str,
    digest: str,
    repo_root: Path,
    use_runsc: bool = False,
    tmp_root: Path | None = None,
) -> dict[str, Any]:
    import numpy as np

    is_track_b = spec.get("track") != "main_complete_automl"
    eid = str(spec["entrant_id"])
    base_tmp_dir = str(tmp_root) if tmp_root is not None else (os.environ.get("TMPDIR") or None)
    if base_tmp_dir:
        Path(base_tmp_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"gc2_qual_{eid}_", dir=base_tmp_dir) as tmp:
        root_tmp = Path(tmp)
        in_dir = root_tmp / "input"
        out_dir = root_tmp / "output"
        payload_dir = root_tmp / "payload"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload_dir.mkdir(parents=True, exist_ok=True)

        stage_minimal_runtime_payload(repo_root, payload_dir, include_qualify_harness=True)
        rng = np.random.default_rng(42)
        X_toy = rng.normal(size=(80, 6))
        y_toy = (X_toy[:, 0] + 0.5 * X_toy[:, 1] > 0).astype(int)
        _stage_container_inputs(
            in_dir,
            entrant_id=eid,
            task_type="binary",
            seed=101,
            time_budget_s=10.0,
            max_evals=3,
            max_workers=4,
            X_train=X_toy[:50],
            y_train=y_toy[:50],
            X_val=X_toy[50:65],
            y_val=y_toy[50:65],
            X_test=X_toy[65:],
        )
        if os.name != "nt":
            try:
                os.chmod(root_tmp, 0o755)
                os.chmod(in_dir, 0o755)
                os.chmod(out_dir, 0o777)
                for f in in_dir.iterdir():
                    os.chmod(f, 0o644)
            except OSError:
                pass

        base_mounts = [
            *(["--runtime=runsc"] if use_runsc else []),
            *DEFAULT_DOCKER_RUN_FLAGS,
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
            digest,
        ]
        iso_proc = subprocess.run(
            ["docker", "run", "--rm", *base_mounts, "-c", _ISOLATION_PROBE_PY],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        iso_file = out_dir / "isolation_probe.json"
        iso_data = json.loads(iso_file.read_text(encoding="utf-8")) if iso_file.exists() else {}

        res_proc = subprocess.run(
            ["docker", "run", "--rm", *base_mounts, "-c", _RESOURCE_PROBE_PY],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        res_file = out_dir / "resource_probe.json"
        res_data = json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else {}

        mem_probe = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                *(["--runtime=runsc"] if use_runsc else []),
                "--network=none",
                "--read-only",
                "--user",
                "10001:10001",
                "--memory=64m",
                "--memory-swap=64m",
                "--entrypoint",
                "python",
                digest,
                "-c",
                "buf = bytearray(128 * 1024 * 1024); buf[:] = b'x' * len(buf); print('UNEXPECTED_OOM_BYPASS')",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        mem_limit_enforced = mem_probe.returncode != 0 and "UNEXPECTED_OOM_BYPASS" not in (mem_probe.stdout or "")

        origin_proc = None
        origin_data: dict[str, Any] = {}
        origins_ok = True
        if eid == "amde_v7_1_automl":
            origin_proc = subprocess.run(
                ["docker", "run", "--rm", *base_mounts, "-c", _AMDE_ORIGIN_PROBE_PY],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            origin_file = out_dir / "module_origins.json"
            origin_data = json.loads(origin_file.read_text(encoding="utf-8")) if origin_file.exists() else {}
            origins_ok = origin_proc.returncode == 0 and bool(origin_data)

        worker_proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                *base_mounts,
                "/opt/amde/scripts/gc2_container_worker.py",
                "--input-dir",
                "/input",
                "--output-dir",
                "/output",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        pred_file = out_dir / "predictions.json"
        worker_payload = json.loads(pred_file.read_text(encoding="utf-8")) if pred_file.exists() else {}
        if is_track_b:
            worker_ok = worker_proc.returncode == 0 and worker_payload.get("status") == "ok" and worker_payload.get("y_test_pred") is not None
        else:
            worker_ok = worker_proc.returncode == 0 and worker_payload.get("status") == "ok" and worker_payload.get("y_test_pred") is not None

        smoke = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                *base_mounts,
                "/opt/amde/scripts/gc2_qualify_adapters.py",
                "--entrant",
                eid,
                "--budget-s",
                "16",
                "--out",
                "/output/qual_report.json",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
        qual_file = out_dir / "qual_report.json"
        qual_data = json.loads(qual_file.read_text(encoding="utf-8")) if qual_file.exists() else {}
        smoke_ok = smoke.returncode == 0 and bool(qual_data.get("qualified"))

        iso_passed = iso_proc.returncode == 0 and all(bool(iso_data.get(k)) for k in (
            "non_root",
            "network_none",
            "read_only_root",
            "no_host_secrets",
            "runtime_payload_isolated",
            "writable_output_mount",
            "missing_y_test_contract",
        ))
        res_passed = (
            res_proc.returncode == 0
            and bool(res_data.get("cpu_thread_env_enforced"))
            and bool(res_data.get("tmpfs_noexec_enforced"))
            and bool(res_data.get("pids_limit_enforced"))
            and mem_limit_enforced
        )
        isolation_ok = iso_passed and res_passed
        predictive_ok = worker_ok and smoke_ok and origins_ok
        all_ok = isolation_ok and predictive_ok
        if all_ok:
            status_str = "QUALIFIED_LINUX_CONTAINER"
        elif is_track_b and isolation_ok and worker_payload.get("status") == "unavailable_external_access":
            status_str = "EXCLUDED_MISSING_OFFLINE_WEIGHTS"
        else:
            status_str = "BUILD_OR_SMOKE_FAILED"
        logs_tail: dict[str, Any] = {
            "isolation_stderr": (iso_proc.stderr or "")[-400:],
            "resource_probe_rc": res_proc.returncode,
            "resource_stdout": (res_proc.stdout or "")[-300:],
            "resource_stderr": (res_proc.stderr or "")[-400:],
            "memory_probe_rc": mem_probe.returncode,
            "worker_stderr": (worker_proc.stderr or "")[-400:],
            "smoke_stderr": (smoke.stderr or "")[-600:],
        }
        if origin_proc is not None:
            logs_tail["origin_stderr"] = (origin_proc.stderr or "")[-400:]
        result: dict[str, Any] = {
            "runtime_used": "runsc" if use_runsc else "runc",
            "runsc_version": _probe_runsc_version() if use_runsc else None,
            "container_isolation_passed": isolation_ok,
            "predictive_qualified": predictive_ok,
            "container_smoke_passed": all_ok,
            "isolation_checks": {
                "non_root": bool(iso_data.get("non_root")),
                "network_none": bool(iso_data.get("network_none")),
                "read_only_root": bool(iso_data.get("read_only_root")),
                "no_host_secrets": bool(iso_data.get("no_host_secrets")),
                "runtime_payload_isolated": bool(iso_data.get("runtime_payload_isolated")),
                "writable_output_mount": bool(iso_data.get("writable_output_mount")),
                "missing_y_test_contract": bool(iso_data.get("missing_y_test_contract")),
            },
            "resource_enforcement_checks": {
                "cpu_thread_env_enforced": bool(res_data.get("cpu_thread_env_enforced")),
                "tmpfs_noexec_enforced": bool(res_data.get("tmpfs_noexec_enforced")),
                "pids_limit_enforced": bool(res_data.get("pids_limit_enforced")),
                "pids_spawned_before_limit": res_data.get("pids_spawned_before_limit"),
                "memory_limit_enforced": mem_limit_enforced,
            },
            "worker_smoke_status": worker_payload.get("status"),
            "qualification_report": qual_data,
            "logs_tail": logs_tail,
            "status": status_str,
        }
        if eid == "amde_v7_1_automl":
            result["module_origins"] = origin_data
        return result


def qualify_container_fleet(
    docker_dir: Path,
    repo_root: Path,
    *,
    build: bool = False,
    entrant_filter: str | None = None,
    require_gvisor: bool = False,
    reuse_manifest: Path | None = None,
    tmp_root: Path | None = None,
) -> dict[str, Any]:
    docker_ok, docker_detail, has_runsc = _probe_docker()
    runsc_ver = _probe_runsc_version() if has_runsc else None
    if build and require_gvisor and not (docker_ok and has_runsc):
        raise RuntimeError(
            f"--require-gvisor set, but Docker+runsc is unavailable: docker_ok={docker_ok}, has_runsc={has_runsc}, detail={docker_detail}"
        )

    reused_by_eid: dict[str, dict[str, Any]] = {}
    if reuse_manifest and reuse_manifest.is_file():
        old_doc = json.loads(reuse_manifest.read_text(encoding="utf-8"))
        for old_img in old_doc.get("images", []):
            reused_by_eid[str(old_img.get("entrant_id", ""))] = dict(old_img)

    images: list[dict[str, Any]] = []
    static_ok = True

    specs = [s for s in ENTRANTS if (entrant_filter is None or s["entrant_id"] == entrant_filter)]
    if entrant_filter and not specs:
        raise ValueError(f"Unknown entrant_id {entrant_filter!r}")

    runtime_hash = hashlib.sha256()
    for rel_src in (
        "scripts/gc2_container_worker.py",
        "src/amde/arena/gc2/adapters.py",
        "src/amde/arena/gc2/protocol.py",
        "src/amde/arena/gc2/registry.py",
    ):
        src_p = repo_root / rel_src
        if src_p.is_file():
            runtime_hash.update(rel_src.encode("utf-8"))
            runtime_hash.update(src_p.read_bytes())
    worker_code_sha = runtime_hash.hexdigest()

    for spec in specs:
        df_path = docker_dir / spec["dockerfile"]
        df_sha = _sha256_file(df_path)
        sec_issues = validate_dockerfile_security(df_path)
        if sec_issues:
            static_ok = False

        prev = reused_by_eid.get(spec["entrant_id"])
        if (
            prev is not None
            and prev.get("dockerfile_sha256") == df_sha
            and prev.get("worker_code_sha256") == worker_code_sha
            and bool(prev.get("container_smoke_passed"))
            and bool(prev.get("image_digest"))
            and (not require_gvisor or prev.get("runtime_used") == "runsc")
        ):
            images.append(prev)
            continue

        entry: dict[str, Any] = {
            "entrant_id": spec["entrant_id"],
            "track": spec["track"],
            "dockerfile": f"docker/gc2/{spec['dockerfile']}",
            "dockerfile_sha256": df_sha,
            "worker_code_sha256": worker_code_sha,
            "python_base": spec["python"],
            "verified_pins": spec["pins"],
            "requires_jvm": spec["requires_jvm"],
            "offline_notes": spec["offline_notes"],
            "non_root_uid_gid": "10001:10001",
            "static_security_ok": len(sec_issues) == 0,
            "static_security_issues": sec_issues,
            "image_tag": f"amde/gc2-{spec['entrant_id']}:2.0.0",
            "image_digest": None,
            "sbom_packages": [],
            "container_smoke_passed": False,
            "isolation_checks": {
                "non_root": False,
                "network_none": False,
                "read_only_root": False,
                "no_host_secrets": False,
                "runtime_payload_isolated": False,
                "writable_output_mount": False,
                "missing_y_test_contract": False,
            },
            "status": "SPECIFIED_UNBUILT",
        }

        if build and docker_ok and not sec_issues:
            tag = entry["image_tag"]
            b_proc = subprocess.run(
                ["docker", "build", "--progress=plain", "-f", str(df_path), "-t", tag, str(docker_dir)],
                check=False,
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if b_proc.returncode == 0:
                insp = subprocess.run(
                    ["docker", "image", "inspect", tag, "--format", "{{.Id}}"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                digest = insp.stdout.strip() or None
                entry["image_digest"] = digest
                sbom = subprocess.run(
                    ["docker", "run", "--rm", "--network=none", "--entrypoint", "python", digest or tag, "-m", "pip", "freeze"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if sbom.returncode == 0:
                    entry["sbom_packages"] = [line.strip() for line in sbom.stdout.splitlines() if line.strip()]
                if digest:
                    entry.update(
                        _qualify_Built_Image(
                            spec,
                            tag=tag,
                            digest=digest,
                            repo_root=repo_root,
                            use_runsc=has_runsc,
                            tmp_root=tmp_root,
                        )
                    )
                else:
                    entry["status"] = "MISSING_IMAGE_DIGEST"
            else:
                entry["status"] = "DOCKER_BUILD_FAILED"
                entry["build_stderr_tail"] = (b_proc.stderr or "")[-3000:]
        elif not docker_ok:
            entry["status"] = "BLOCKED_DOCKER_DAEMON_UNAVAILABLE"

        images.append(entry)

    main_imgs = [img for img in images if img["track"] == "main_complete_automl"]
    if not docker_ok:
        qual_status = "BLOCKED_DOCKER_DAEMON_UNAVAILABLE"
        iso_tier = "UNQUALIFIED_NO_LINUX_DOCKER_ENGINE"
    elif images and all(img["container_smoke_passed"] for img in (main_imgs or images)):
        qual_status = "QUALIFIED_GVISOR_SANDBOXED" if has_runsc else "QUALIFIED_STANDARD_DOCKER_TIER1_ONLY"
        iso_tier = "GVISOR_RUNSC" if has_runsc else "DOCKER_NON_ROOT_HARDENED"
    else:
        qual_status = "PARTIAL_OR_FAILED_BUILD"
        iso_tier = "INCOMPLETE"

    from amde.arena.gc2.store import scrub_secrets

    return {
        "schema_version": "gc2_container_image_manifest_v1",
        "protocol_version": "2.0.0",
        "qualification_status": qual_status,
        "runtime_isolation_tier": iso_tier,
        "docker_daemon_available": docker_ok,
        "docker_probe_detail": scrub_secrets(docker_detail),
        "gvisor_runsc_available": has_runsc,
        "runsc_version": runsc_ver,
        "github_actions_gvisor_verified": bool(has_runsc and os.environ.get("GITHUB_ACTIONS") == "true" and qual_status == "QUALIFIED_GVISOR_SANDBOXED"),
        "host_measurements": {
            "os": platform.platform(),
            "cpu_model": "Measured at qualification runtime",
            "cpu_count_logical": os.cpu_count(),
        },
        "trust_boundary_statement": (
            "Hardened non-root Linux containers (--network=none, --read-only, --cap-drop=ALL, "
            "--security-opt=no-new-privileges, --pids-limit=256, --memory-swap==--memory) satisfy Tier-1 vetted open-source entrant isolation. "
            "Arbitrary untrusted third-party contributor code requires gVisor (runsc) or Firecracker/Kata microVM isolation "
            "and must not be executed under ordinary Docker or host CI."
        ),
        "default_runtime_flags": DEFAULT_DOCKER_RUN_FLAGS,
        "static_validation_passed": static_ok,
        "images": images,
    }


def merge_entrant_manifests(report_paths: list[Path]) -> dict[str, Any]:
    """Merge per-entrant Linux CI qualification JSONs into one consolidated manifest."""
    if not report_paths:
        raise ValueError("No per-entrant report paths supplied for merge.")
    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(report_paths)]
    by_eid: dict[str, dict[str, Any]] = {}
    for doc in loaded:
        for img in doc.get("images", []):
            by_eid[str(img["entrant_id"])] = img
    ordered_imgs = [by_eid[s["entrant_id"]] for s in ENTRANTS if s["entrant_id"] in by_eid]
    main_imgs = [i for i in ordered_imgs if i.get("track") == "main_complete_automl"]
    all_main_ok = len(main_imgs) == 10 and all(bool(i.get("container_smoke_passed")) and bool(i.get("image_digest")) for i in main_imgs)
    has_runsc = bool(loaded) and all(bool(d.get("gvisor_runsc_available")) for d in loaded)
    docker_ok = all(bool(d.get("docker_daemon_available")) for d in loaded)
    qual_status = (
        ("QUALIFIED_GVISOR_SANDBOXED" if has_runsc else "QUALIFIED_STANDARD_DOCKER_TIER1_ONLY")
        if (docker_ok and all_main_ok)
        else ("BLOCKED_DOCKER_DAEMON_UNAVAILABLE" if not docker_ok else "PARTIAL_OR_FAILED_BUILD")
    )
    return {
        "schema_version": "gc2_container_image_manifest_v1",
        "protocol_version": "2.0.0",
        "qualification_status": qual_status,
        "runtime_isolation_tier": ("GVISOR_RUNSC" if has_runsc else "DOCKER_NON_ROOT_HARDENED") if docker_ok else "UNQUALIFIED_NO_LINUX_DOCKER_ENGINE",
        "docker_daemon_available": docker_ok,
        "docker_probe_detail": loaded[0].get("docker_probe_detail", "merged CI qualification"),
        "gvisor_runsc_available": has_runsc,
        "runsc_version": next((d.get("runsc_version") for d in loaded if d.get("runsc_version")), None),
        "github_actions_gvisor_verified": all(bool(d.get("github_actions_gvisor_verified")) for d in loaded) and bool(loaded),
        "host_measurements": loaded[0].get("host_measurements", {}),
        "trust_boundary_statement": loaded[0].get("trust_boundary_statement", ""),
        "default_runtime_flags": DEFAULT_DOCKER_RUN_FLAGS,
        "static_validation_passed": all(bool(d.get("static_validation_passed")) for d in loaded),
        "images": ordered_imgs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "image_manifest.json")
    parser.add_argument("--build", action="store_true", help="Attempt live docker build and smoke checks if daemon available")
    parser.add_argument("--entrant", type=str, default=None, help="Build/qualify a single entrant_id")
    parser.add_argument("--merge-dir", type=Path, default=None, help="Merge per-entrant JSON reports under this directory")
    parser.add_argument("--require-gvisor", action="store_true", help="Fail closed unless Docker+runsc gVisor sandbox is active")
    parser.add_argument("--reuse-manifest", type=Path, default=None, help="Reuse already-qualified matching entries from manifest")
    parser.add_argument("--tmp-root", type=Path, default=None, help="Override temp directory for qualification workspaces")
    args = parser.parse_args()

    if args.tmp_root is not None:
        args.tmp_root.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(args.tmp_root)

    if args.merge_dir is not None:
        files = sorted(args.merge_dir.rglob("gc2_qual_*.json"))
        manifest = merge_entrant_manifests(files)
        args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"qualification_status": manifest["qualification_status"], "image_count": len(manifest["images"])}, indent=2))
        main_imgs = [i for i in manifest["images"] if i.get("track") == "main_complete_automl"]
        all_ok = len(main_imgs) == 10 and all(bool(i.get("container_smoke_passed")) for i in main_imgs)
        return 0 if all_ok else 1

    manifest = qualify_container_fleet(
        args.docker_dir,
        args.repo_root,
        build=bool(args.build),
        entrant_filter=args.entrant,
        require_gvisor=bool(args.require_gvisor),
        reuse_manifest=args.reuse_manifest,
        tmp_root=args.tmp_root,
    )
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"qualification_status": manifest["qualification_status"], "docker_daemon_available": manifest["docker_daemon_available"], "image_count": len(manifest["images"])}, indent=2))
    if args.build:
        target_imgs = [i for i in manifest["images"] if i.get("track") == "main_complete_automl"] or manifest["images"]
        if not manifest["docker_daemon_available"]:
            return 2
        if not all(bool(i.get("container_smoke_passed")) for i in target_imgs):
            return 1
    return 0 if manifest["static_validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
