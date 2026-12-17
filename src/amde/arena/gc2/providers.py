"""Provider capability probes and adapters for the GC2 federated compute cluster."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .cluster import (
    OfficialExecutionAuth,
    ProviderAuthState,
    RuntimeQualificationState,
)
from .protocol import DataOfficiality


def _probe_binary(candidates: Sequence[str]) -> str | None:
    for c in candidates:
        p = shutil.which(c)
        if p:
            return p
        if Path(c).is_file():
            return c
    return None


def probe_all_providers(repo_root: Path | None = None) -> dict[str, Any]:
    """Probe real local authentication & qualification state for every GC2 provider."""
    root = (repo_root or Path(__file__).resolve().parents[4]).resolve()
    manifest_path = root / "docker" / "gc2" / "image_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    gvisor_ok = bool(manifest.get("gvisor_runsc_available"))
    gha_gvisor_ok = bool(manifest.get("github_actions_gvisor_verified"))

    # 1. GitHub Actions
    gh_bin = _probe_binary(["gh", "gh.exe", "/mnt/c/Program Files/GitHub CLI/gh.exe"])
    gh_auth = ProviderAuthState.NOT_CONNECTED.value
    gh_detail = "gh CLI not found"
    if gh_bin:
        try:
            proc = subprocess.run(
                [gh_bin, "auth", "status"],
                check=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0:
                gh_auth = ProviderAuthState.AUTHENTICATED.value
                gh_detail = "gh authenticated"
            else:
                gh_detail = "gh not authenticated"
        except (subprocess.SubprocessError, OSError) as exc:
            gh_detail = f"gh probe error: {type(exc).__name__}"

    # 2. Cloudflare (Control Plane + Pages)
    wrangler_cfg = Path.home() / ".config" / ".wrangler" / "config" / "default.toml"
    cf_auth = ProviderAuthState.AUTHENTICATED.value if wrangler_cfg.is_file() else ProviderAuthState.NOT_CONNECTED.value
    cf_detail = f"wrangler config present ({wrangler_cfg.name})" if wrangler_cfg.is_file() else "wrangler not configured"

    # 3. Kaggle
    kaggle_bin = _probe_binary(["kaggle", "/home/lnta/.local/bin/kaggle"])
    kaggle_cred = Path.home() / ".kaggle" / "credentials.json"
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    kaggle_auth = (
        ProviderAuthState.AUTHENTICATED.value
        if (kaggle_bin and (kaggle_cred.is_file() or kaggle_json.is_file()))
        else ProviderAuthState.NOT_CONNECTED.value
    )
    kaggle_detail = "Kaggle CLI + credentials present" if kaggle_auth == ProviderAuthState.AUTHENTICATED.value else "Kaggle CLI or credentials missing"

    # 4. Hugging Face
    hf_bin = _probe_binary(["hf", "huggingface-cli", "/home/lnta/apex_env/bin/hf"])
    hf_token_file = Path.home() / ".cache" / "huggingface" / "token"
    hf_auth = ProviderAuthState.NOT_CONNECTED.value
    hf_detail = "Not logged in"
    if hf_bin and hf_token_file.is_file():
        try:
            proc = subprocess.run([hf_bin, "auth", "whoami"], check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=8)
            if proc.returncode == 0:
                hf_auth = ProviderAuthState.AUTHENTICATED.value
                hf_detail = "hf authenticated"
        except (subprocess.SubprocessError, OSError) as exc:
            hf_detail = f"hf probe error: {type(exc).__name__}"

    # 5. Local WSL2 Docker + gVisor
    docker_bin = _probe_binary(["docker", "/usr/bin/docker"])
    runsc_bin = _probe_binary(["runsc", "/usr/bin/runsc"])
    wsl_docker_access = False
    wsl_detail = "docker or runsc missing"
    if docker_bin and runsc_bin:
        try:
            p = subprocess.run(
                [docker_bin, "info", "--format", "{{.ServerVersion}} {{json .Runtimes}}"],
                check=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=6,
            )
            if p.returncode == 0 and "runsc" in p.stdout.lower():
                wsl_docker_access = True
                wsl_detail = "docker + runsc reachable by current user"
            else:
                wsl_detail = "docker & runsc binaries installed; current shell lacks docker socket permission"
        except (subprocess.SubprocessError, OSError) as exc:
            wsl_detail = f"docker probe failed: {type(exc).__name__}"

    providers = [
        {
            "provider": "github_actions",
            "role": "Automated distributed worker pool",
            "auth_state": gh_auth,
            "technical_capability": "ubuntu-24.04 Linux runners (4 vCPU, 16 GiB RAM)",
            "runtime_qualification": (
                RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED.value
                if gha_gvisor_ok
                else RuntimeQualificationState.RUNC_TIER1_ONLY.value
            ),
            "official_execution_auth": (
                OfficialExecutionAuth.OFFICIAL_AUTHORIZED.value
                if (gh_auth == ProviderAuthState.AUTHENTICATED.value and gha_gvisor_ok)
                else OfficialExecutionAuth.NON_OFFICIAL_ONLY.value
            ),
            "detail": gh_detail,
        },
        {
            "provider": "cloudflare",
            "role": "Control plane (Workers + D1 Free Tier) & Public Observatory (Pages)",
            "auth_state": cf_auth,
            "technical_capability": "Workers + D1 SQLite (500MB/DB free tier) + Pages TLS/SSE",
            "runtime_qualification": RuntimeQualificationState.NON_DOCKER_BATCH.value,
            "official_execution_auth": OfficialExecutionAuth.NON_OFFICIAL_ONLY.value,
            "detail": cf_detail,
        },
        {
            "provider": "kaggle",
            "role": "Remote batch worker adapter (NON-OFFICIAL pilot only)",
            "auth_state": kaggle_auth,
            "technical_capability": "Batch notebook/script kernels (CPU/GPU), no nested gVisor",
            "runtime_qualification": RuntimeQualificationState.NON_DOCKER_BATCH.value,
            "official_execution_auth": OfficialExecutionAuth.NON_OFFICIAL_ONLY.value,
            "detail": kaggle_detail,
        },
        {
            "provider": "local_wsl2",
            "role": "Development & gVisor reference worker",
            "auth_state": ProviderAuthState.AUTHENTICATED.value,
            "technical_capability": "Docker 29.10.2 + runsc release-20261214.0 (systrap)",
            "runtime_qualification": (
                RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED.value
                if wsl_docker_access
                else RuntimeQualificationState.UNQUALIFIED.value
            ),
            "official_execution_auth": (
                OfficialExecutionAuth.OFFICIAL_AUTHORIZED.value
                if wsl_docker_access
                else OfficialExecutionAuth.DENIED.value
            ),
            "detail": wsl_detail,
        },
        {
            "provider": "huggingface",
            "role": "Optional Observatory mirror only (not worker)",
            "auth_state": hf_auth,
            "technical_capability": "Docker Spaces hosting (unconnected)",
            "runtime_qualification": RuntimeQualificationState.UNQUALIFIED.value,
            "official_execution_auth": OfficialExecutionAuth.DENIED.value,
            "detail": hf_detail,
        },
        {
            "provider": "google_colab",
            "role": "Interactive notebook validation only (never automated worker)",
            "auth_state": ProviderAuthState.NOT_CONNECTED.value,
            "technical_capability": "Interactive validation notebook only",
            "runtime_qualification": RuntimeQualificationState.UNQUALIFIED.value,
            "official_execution_auth": OfficialExecutionAuth.DENIED.value,
            "detail": "Permitted strictly for interactive validation, never automated distributed compute",
        },
    ]
    return {"providers": providers, "gvisor_manifest_qualified": gvisor_ok}


class GitHubActionsWorkerAdapter:
    """Dispatches sharded GC2 federated workers via GitHub Actions workflow_dispatch."""

    def __init__(self, *, repo: str = "lntangu/AMDE-Autonomous-ML-Discovery-Engine", workflow: str = "gc2-federated-worker.yml") -> None:
        self.repo = repo
        self.workflow = workflow
        self.gh_bin = _probe_binary(["gh", "gh.exe", "/mnt/c/Program Files/GitHub CLI/gh.exe"])

    def dispatch(
        self,
        *,
        ref: str | None = None,
        campaign_id: str,
        officiality: str = DataOfficiality.DEMO_NON_OFFICIAL.value,
        control_plane_url: str,
        shard_id: int = 0,
        max_tasks: int = 4,
    ) -> dict[str, Any]:
        configured_ref = os.environ.get("GC2_PROTECTED_REF", "").strip()
        if not configured_ref.startswith("refs/heads/") or configured_ref == "refs/heads/":
            raise RuntimeError(
                "GC2_PROTECTED_REF must be configured as the exact protected branch ref "
                "(refs/heads/<branch>) before workflow dispatch."
            )
        expected_branch = configured_ref.removeprefix("refs/heads/")
        selected_ref = (ref or expected_branch).strip()
        if selected_ref.startswith("refs/heads/"):
            selected_ref = selected_ref.removeprefix("refs/heads/")
        if selected_ref != expected_branch:
            raise ValueError(
                f"Requested workflow ref {selected_ref!r} does not match configured protected ref "
                f"{expected_branch!r}."
            )
        if not self.gh_bin:
            raise RuntimeError("gh CLI binary not found for GitHubActionsWorkerAdapter.")
        off_val = DataOfficiality(officiality).value
        cmd = [
            self.gh_bin,
            "workflow",
            "run",
            self.workflow,
            "-R",
            self.repo,
            "--ref",
            selected_ref,
            "-f",
            f"campaign_id={campaign_id}",
            "-f",
            f"control_plane_url={control_plane_url}",
            "-f",
            f"officiality={off_val}",
            "-f",
            f"shard_id={int(shard_id)}",
            "-f",
            f"max_tasks={int(max_tasks)}",
        ]
        proc = subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(f"gh workflow run failed: {(proc.stderr or proc.stdout).strip()}")
        return {"dispatched": True, "workflow": self.workflow, "ref": selected_ref, "officiality": off_val, "stdout": proc.stdout.strip()}


class KaggleBatchWorkerAdapter:
    """Executes bounded DEMO_NON_OFFICIAL batch tasks on Kaggle Kernels (never OFFICIAL_SANDBOXED)."""

    runtime_qualification = RuntimeQualificationState.NON_DOCKER_BATCH
    official_auth = OfficialExecutionAuth.NON_OFFICIAL_ONLY

    def __init__(self, *, username: str = "lntangu", kaggle_bin: str | None = None) -> None:
        self.username = username
        self.kaggle_bin = kaggle_bin or _probe_binary(["kaggle", "/home/lnta/.local/bin/kaggle"])

    @staticmethod
    def build_kernel_bundle(
        target_dir: Path,
        *,
        username: str,
        slug: str,
        task: Mapping[str, Any],
    ) -> Path:
        if task.get("officiality") == DataOfficiality.OFFICIAL_SANDBOXED.value:
            raise PermissionError("KaggleBatchWorkerAdapter is strictly prohibited from OFFICIAL_SANDBOXED execution.")
        target_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": f"{username}/{slug}",
            "title": slug,
            "code_file": "gc2_kaggle_batch.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "false",
            "enable_tpu": "false",
            "enable_internet": "false",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (target_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        task_json = json.dumps(dict(task))
        script = f'''"""AMDE GC2 NON-OFFICIAL Kaggle Batch Worker Task ({task.get("task_id")})."""
import hashlib
import json
import time
from pathlib import Path
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

TASK = json.loads({task_json!r})
t0 = time.perf_counter()
seed = int(TASK.get("seed", 101))
task_type = str(TASK.get("task_type", "binary"))

if task_type == "regression":
    X, y = make_regression(n_samples=240, n_features=12, noise=0.2, random_state=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed)
    m = HistGradientBoostingRegressor(max_iter=40, random_state=seed).fit(X_tr, y_tr)
    pred = m.predict(X_te)
    rmse = float(root_mean_squared_error(y_te, pred))
    dummy_rmse = float(root_mean_squared_error(y_te, [float(y_tr.mean())] * len(y_te)))
    skill = max(-1.0, min(1.0, 1.0 - rmse / max(dummy_rmse, 1e-12)))
    raw = skill
else:
    X, y = make_classification(n_samples=240, n_features=12, random_state=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    m = HistGradientBoostingClassifier(max_iter=40, random_state=seed).fit(X_tr, y_tr)
    proba = m.predict_proba(X_te)[:, 1]
    raw = float(roc_auc_score(y_te, proba))
    skill = max(-1.0, min(1.0, 2.0 * (raw - 0.5)))

elapsed = round(time.perf_counter() - t0, 4)
res = {{
    "task_id": TASK["task_id"],
    "lease_id": TASK.get("lease_id"),
    "attempt_number": int(TASK.get("attempt_number", 1)),
    "officiality": "DEMO_NON_OFFICIAL",
    "provider": "kaggle",
    "state": "COMPLETED",
    "score": round(raw, 6),
    "skill_score": round(skill, 6),
    "baseline_score": 0.5 if task_type != "regression" else 0.0,
    "train_time_s": elapsed,
    "note": "NON-OFFICIAL Kaggle batch execution; never enters official GC2 standings.",
}}
canon = json.dumps(res, sort_keys=True, separators=(",", ":")).encode("utf-8")
res["bundle_sha256"] = hashlib.sha256(canon).hexdigest()
Path("gc2_kaggle_result.json").write_text(json.dumps(res, indent=2) + "\\n", encoding="utf-8")
print("GC2_KAGGLE_BATCH_OK", res["bundle_sha256"])
'''
        (target_dir / "gc2_kaggle_batch.py").write_text(script, encoding="utf-8")
        return target_dir

    def run_task_blocking(
        self,
        task: Mapping[str, Any],
        *,
        slug: str = "amde-gc2-non-official-pilot",
        poll_timeout_s: float = 240.0,
    ) -> dict[str, Any]:
        if not self.kaggle_bin:
            raise RuntimeError("Kaggle CLI not found.")
        if task.get("officiality") == DataOfficiality.OFFICIAL_SANDBOXED.value:
            raise PermissionError("KaggleBatchWorkerAdapter refuses OFFICIAL_SANDBOXED tasks.")

        with tempfile.TemporaryDirectory(prefix="gc2_kaggle_", dir=os.environ.get("TMPDIR")) as tmp:
            kdir = Path(tmp) / "kernel"
            out_dir = Path(tmp) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            self.build_kernel_bundle(kdir, username=self.username, slug=slug, task=task)

            push = subprocess.run([self.kaggle_bin, "kernels", "push", "-p", str(kdir)], check=False, capture_output=True, text=True, timeout=60)
            if push.returncode != 0:
                raise RuntimeError(f"kaggle kernels push failed: {(push.stderr or push.stdout).strip()}")

            kernel_ref = f"{self.username}/{slug}"
            deadline = time.monotonic() + float(poll_timeout_s)
            status_txt = ""
            while time.monotonic() < deadline:
                st = subprocess.run([self.kaggle_bin, "kernels", "status", kernel_ref], check=False, capture_output=True, text=True, timeout=30)
                status_txt = (st.stdout or "") + (st.stderr or "")
                low = status_txt.lower()
                if "complete" in low:
                    break
                if "error" in low or "cancel" in low:
                    raise RuntimeError(f"Kaggle kernel failed: {status_txt.strip()}")
                time.sleep(8.0)
            else:
                raise TimeoutError(f"Kaggle kernel timed out after {poll_timeout_s}s: {status_txt.strip()}")

            dl = subprocess.run(
                [self.kaggle_bin, "kernels", "output", kernel_ref, "-p", str(out_dir)],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if dl.returncode != 0:
                raise RuntimeError(f"kaggle kernels output failed: {(dl.stderr or dl.stdout).strip()}")

            res_file = out_dir / "gc2_kaggle_result.json"
            if not res_file.is_file():
                raise FileNotFoundError(f"Kaggle kernel output missing gc2_kaggle_result.json in {out_dir}")
            data = json.loads(res_file.read_text(encoding="utf-8"))
            check_obj = {k: v for k, v in data.items() if k != "bundle_sha256"}
            expected = hashlib.sha256(json.dumps(check_obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if data.get("bundle_sha256") != expected:
                raise ValueError(f"Kaggle result SHA-256 mismatch: expected={expected}, got={data.get('bundle_sha256')}")
            return data
