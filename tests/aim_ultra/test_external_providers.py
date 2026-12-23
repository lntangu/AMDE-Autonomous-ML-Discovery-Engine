"""Focused tests for EXT-001 external provider connectors, registry, and CLI projection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from amde.aim_ultra.cli import main as cli_main, project_providers
from amde.aim_ultra.contracts import ContractValidationError, TamperDetectedError, strict_canonical_json
from amde.aim_ultra.providers import (
    ExternalProviderRegistry,
    GitHubProviderAdapter,
    HuggingFaceHubAdapter,
    McpProviderAdapter,
    McpServerSpec,
    OpenMLProviderAdapter,
    ProviderApprovalRequiredError,
    ProviderAuthError,
    ProviderError,
    ProviderQuotaError,
    ProviderUnavailableError,
    build_governed_dataset_record,
    create_default_provider_registry,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_providers_zero_eager_torch_and_zero_network_on_import() -> None:
    code = (
        "import sys; "
        "import amde.aim_ultra.providers as p; "
        "assert 'torch' not in sys.modules; "
        "reg = p.create_default_provider_registry(); "
        "assert list(reg.list_providers()) == ['github', 'huggingface', 'kaggle', 'mcp', 'openml']; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_auth_inspection_is_presence_only_and_never_leaks_secrets(tmp_path: Path) -> None:
    secret_hf = "hf_SUPER_SECRET_TOKEN_DO_NOT_LEAK_12345"
    secret_gh = "ghp_SUPER_SECRET_TOKEN_DO_NOT_LEAK_67890"
    secret_oml = "openml_SUPER_SECRET_KEY_DO_NOT_LEAK_ABCDE"

    env = {
        "HF_TOKEN": secret_hf,
        "GITHUB_TOKEN": secret_gh,
        "OPENML_API_KEY": secret_oml,
    }
    hf = HuggingFaceHubAdapter(env=env, home_dir=tmp_path)
    gh = GitHubProviderAdapter(env=env)
    oml = OpenMLProviderAdapter(env=env, home_dir=tmp_path)

    for adapter, secret in ((hf, secret_hf), (gh, secret_gh), (oml, secret_oml)):
        status = adapter.inspect_auth_status()
        assert status.configured is True
        serialized = strict_canonical_json(status.to_dict())
        assert secret not in serialized


def test_huggingface_discovery_error_mapping_and_verified_download(tmp_path: Path) -> None:
    sample_bytes = b'{"example": 1}\n'
    sample_sha = _sha256_bytes(sample_bytes)

    def transport(url: str, headers: dict, timeout_s: float):
        if "/api/datasets" in url:
            payload = [
                {
                    "id": "org/clean-bench",
                    "sha": "abc123",
                    "tags": ["license:apache-2.0", "task_categories:tabular"],
                    "downloads": 420,
                    "gated": False,
                },
                {
                    "id": "org/gpl-bench",
                    "sha": "def456",
                    "tags": ["license:gpl-3.0"],
                    "downloads": 12,
                    "gated": True,
                },
            ]
            return 200, json.dumps(payload).encode("utf-8"), {}
        if "/api/models" in url:
            return 200, json.dumps([{"id": "org/small-model", "tags": ["license:mit"], "downloads": 99}]).encode("utf-8"), {}
        if "/resolve/main/data/sample.jsonl" in url:
            return 200, sample_bytes, {}
        return 404, b"not found", {}

    hf = HuggingFaceHubAdapter(transport=transport, home_dir=tmp_path)
    ds = hf.discover_datasets("bench", limit=5)
    assert len(ds) == 2
    assert ds[0]["license_id"] == "apache-2.0" and ds[0]["permissive_license"] is True
    assert ds[1]["license_id"] == "gpl-3.0" and ds[1]["permissive_license"] is False

    models = hf.discover_models("small", limit=5)
    assert models[0]["resource_id"] == "org/small-model" and models[0]["permissive_license"] is True

    job = hf.get_job_status("org/clean-bench")
    assert job.state == "unknown"

    rec = hf.download_job_outputs(
        "org/clean-bench",
        tmp_path / "dl",
        expected_sha256_map={"data/sample.jsonl": sample_sha},
    )
    assert rec.verified_against_expected is True
    assert rec.files_sha256 == {"data/sample.jsonl": sample_sha}

    with pytest.raises(TamperDetectedError):
        hf.download_job_outputs(
            "org/clean-bench",
            tmp_path / "dl_bad",
            expected_sha256_map={"data/sample.jsonl": "0" * 64},
        )

    with pytest.raises(TamperDetectedError):
        hf.download_job_outputs("org/clean-bench", tmp_path / "dl_trav", filenames=["../escape.txt"])

    with pytest.raises(TamperDetectedError):
        hf.download_job_outputs("org/clean-bench", tmp_path / "dl_res", filenames=["CON.txt"])


def test_http_error_classification_and_https_only_guard() -> None:
    with pytest.raises(ContractValidationError):
        HuggingFaceHubAdapter(api_base="http://insecure.example.com")

    hf_401 = HuggingFaceHubAdapter(transport=lambda u, h, t: (401, b"unauthorized", {}))
    with pytest.raises(ProviderAuthError) as exc_auth:
        hf_401.discover_datasets("test")
    assert exc_auth.value.retryable is False

    hf_429 = HuggingFaceHubAdapter(transport=lambda u, h, t: (429, b"rate limit", {}))
    with pytest.raises(ProviderQuotaError) as exc_quota:
        hf_429.discover_datasets("test")
    assert exc_quota.value.retryable is False

    hf_503 = HuggingFaceHubAdapter(transport=lambda u, h, t: (503, b"unavailable", {}))
    with pytest.raises(ProviderError) as exc_srv:
        hf_503.discover_datasets("test")
    assert exc_srv.value.retryable is True


def test_openml_and_github_adapters_offline(tmp_path: Path) -> None:
    openml_list = {
        "data": {
            "dataset": [
                {"did": 31, "name": "credit-g", "version": 1, "status": "active", "licence": "CC-BY-4.0"},
                {"did": 61, "name": "iris", "version": 1, "status": "active", "licence": "Public-Domain"},
            ]
        }
    }
    openml_run = {"run": {"run_id": 1001, "error_message": ""}}
    openml_meta = b'{"data_set_description": {"id": 31}}'

    oml_seen_urls: list[str] = []

    def oml_transport(url: str, headers: dict, timeout_s: float):
        oml_seen_urls.append(url)
        if "/data/list/data_name/no_such_ds/" in url:
            return 412, b'{"error":{"code":"372","message":"No results"}}', {}
        if "/data/list/" in url:
            return 200, json.dumps(openml_list).encode("utf-8"), {}
        if "/run/1001" in url:
            return 200, json.dumps(openml_run).encode("utf-8"), {}
        if "/data/31" in url:
            return 200, openml_meta, {}
        return 404, b"{}", {}

    oml = OpenMLProviderAdapter(transport=oml_transport, home_dir=tmp_path)
    ds = oml.discover_datasets("credit", limit=10)
    assert any("/data/list/data_name/credit/limit/10" in u for u in oml_seen_urls)
    assert len(ds) == 1 and ds[0]["did"] == 31 and ds[0]["permissive_license"] is True
    assert oml.discover_datasets("no_such_ds", limit=5) == []
    assert oml.get_job_status("1001").state == "complete"
    dl = oml.download_job_outputs(
        "31", tmp_path / "oml", expected_sha256_map={"openml_31_metadata.json": _sha256_bytes(openml_meta)}
    )
    assert dl.verified_against_expected is True

    gh_search = {
        "items": [
            {"full_name": "amde-org/bench-suite", "default_branch": "main", "license": {"spdx_id": "MIT"}, "stargazers_count": 55}
        ]
    }
    gh_run = {"status": "completed", "conclusion": "success"}
    gh_artifacts = b'{"total_count": 1, "artifacts": []}'

    def gh_transport(url: str, headers: dict, timeout_s: float):
        if "/search/repositories" in url:
            return 200, json.dumps(gh_search).encode("utf-8"), {}
        if url.endswith("/runs/999"):
            return 200, json.dumps(gh_run).encode("utf-8"), {}
        if url.endswith("/runs/999/artifacts"):
            return 200, gh_artifacts, {}
        return 404, b"{}", {}

    gh = GitHubProviderAdapter(transport=gh_transport)
    repos = gh.discover_datasets("bench-suite", limit=5)
    assert len(repos) == 1 and repos[0]["license_id"] == "mit" and repos[0]["permissive_license"] is True
    assert gh.get_job_status("amde-org/bench-suite/runs/999").state == "complete"
    gh_dl = gh.download_job_outputs(
        "amde-org/bench-suite/runs/999",
        tmp_path / "gh",
        expected_sha256_map={"gh_run_999_artifacts.json": _sha256_bytes(gh_artifacts)},
    )
    assert gh_dl.verified_against_expected is True

    with pytest.raises(ContractValidationError):
        gh.get_job_status("invalid-ref-format")


def test_mcp_adapter_fail_closed_allowlist_and_mutation_guard(tmp_path: Path) -> None:
    unconfigured = McpProviderAdapter()
    assert unconfigured.inspect_auth_status().configured is False
    with pytest.raises(ProviderUnavailableError):
        unconfigured.discover_datasets("test")

    def mcp_transport(server: str, tool: str, params: dict, timeout_s: float):
        if tool == "discover_datasets":
            return {"datasets": [{"resource_id": "mcp/ds1", "license_id": "mit"}]}
        if tool == "get_job_status":
            return {"state": "running", "raw_status": "active"}
        if tool == "fetch_job_outputs":
            return {"files": {"report.json": '{"ok": true}'}}
        return {"ok": True}

    spec = McpServerSpec(
        server_name="local_ro",
        allowed_tools=("discover_datasets", "get_job_status", "fetch_job_outputs", "delete_dataset"),
        read_only=True,
    )
    mcp = McpProviderAdapter(servers=[spec], transport=mcp_transport)
    assert mcp.inspect_auth_status().configured is True
    assert mcp.discover_datasets("ds1")[0]["resource_id"] == "mcp/ds1"
    assert mcp.get_job_status("job-1").state == "running"

    dl = mcp.download_job_outputs(
        "job-1",
        tmp_path / "mcp",
        expected_sha256_map={"report.json": _sha256_bytes(b'{"ok": true}')},
    )
    assert dl.verified_against_expected is True

    # Unallowlisted tool rejected
    with pytest.raises(ContractValidationError):
        mcp.call_tool("local_ro", "shell_exec", {})

    # Mutating tool rejected even when in allowlist if read_only=True or allow_mutation=False
    with pytest.raises(ProviderApprovalRequiredError):
        mcp.call_tool("local_ro", "delete_dataset", {"id": "1"}, allow_mutation=False)
    with pytest.raises(ProviderApprovalRequiredError):
        mcp.call_tool("local_ro", "delete_dataset", {"id": "1"}, allow_mutation=True)


def test_governed_dataset_record_and_cli_providers_projection(capsys: pytest.CaptureFixture[str]) -> None:
    digest = _sha256_bytes(b"clean")
    rec = build_governed_dataset_record(
        provider="huggingface",
        resource_id="org/clean-bench",
        version="1.0",
        license_id="Apache-2.0",
        files_sha256={"train.jsonl": digest},
    )
    assert rec.license_id == "apache-2.0"

    with pytest.raises(ContractValidationError):
        build_governed_dataset_record(
            provider="huggingface",
            resource_id="org/gpl-bench",
            version="1.0",
            license_id="GPL-3.0",
            files_sha256={"train.jsonl": digest},
        )

    reg = create_default_provider_registry()
    assert isinstance(reg, ExternalProviderRegistry)
    with pytest.raises(ProviderUnavailableError):
        reg.get("nonexistent")

    payload = project_providers()
    assert payload["command"] == "providers"
    assert payload["secrets_exposed"] is False
    assert set(payload["registered_providers"]) == {"github", "huggingface", "kaggle", "mcp", "openml"}

    rc = cli_main(["providers", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "providers"
    assert out["secrets_exposed"] is False
