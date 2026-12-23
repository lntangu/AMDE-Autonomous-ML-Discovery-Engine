"""Offline / mocked test suite for the optional Kaggle Cloud integration foundation (Phase C).

Guarantees zero network calls, zero secret reads, and zero cloud quota consumption.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

from amde.aim_ultra.contracts import (
    AuthorityRole,
    ContractValidationError,
    TamperDetectedError,
    sha256_file,
)
from amde.aim_ultra.failure_atlas import FailureAtlas
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.providers import (
    ExecutionBackendId,
    KaggleProviderAdapter,
    ProviderApprovalRequiredError,
    ProviderAuthError,
    ProviderQuotaError,
    ProviderUnavailableError,
    inspect_gpu_environment_snippet,
    parse_gpu_probe_output,
)


def test_auth_status_presence_only_never_reads_secrets(tmp_path: Path) -> None:
    cfg = tmp_path / ".kaggle"
    cfg.mkdir()
    secret_sentinel = "SUPER_SECRET_TOKEN_DO_NOT_LEAK_999"
    (cfg / "kaggle.json").write_text(
        json.dumps({"username": "u", "key": secret_sentinel}), encoding="utf-8"
    )
    (cfg / "access_token").write_text(secret_sentinel, encoding="utf-8")
    (cfg / "credentials.json").write_text(
        json.dumps({"access_token": secret_sentinel, "refresh_token": secret_sentinel}),
        encoding="utf-8",
    )

    adapter = KaggleProviderAdapter(
        env={"KAGGLE_API_TOKEN": secret_sentinel, "KAGGLE_USERNAME": "u", "KAGGLE_KEY": secret_sentinel},
        kaggle_config_dir=cfg,
        cli_executable="kaggle-mock",
    )
    status = adapter.inspect_auth_status()
    assert status.configured is True
    assert status.cli_available is True
    assert "env:KAGGLE_API_TOKEN" in status.methods_detected
    assert "env:KAGGLE_USERNAME+KAGGLE_KEY" in status.methods_detected
    assert "file:access_token" in status.methods_detected
    assert "file:kaggle.json" in status.methods_detected
    assert "file:credentials.json" in status.methods_detected
    # Verify ZERO secret string appears anywhere in serialized status!
    serialized = json.dumps(status.to_dict())
    assert secret_sentinel not in serialized


def test_missing_cli_and_kagglehub_fail_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setitem(sys.modules, "kagglehub", None)
    adapter = KaggleProviderAdapter(env={})
    with pytest.raises(ProviderUnavailableError, match="not installed"):
        adapter.discover_datasets("tabular")
    with pytest.raises(ProviderUnavailableError, match="kagglehub"):
        adapter.download_via_kagglehub("dataset", "owner/ds")


def test_slug_and_flag_injection_rejected(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    adapter = KaggleProviderAdapter(
        cli_executable="kaggle-mock",
        command_runner=lambda argv, timeout: (calls.append(list(argv)) or (0, "", "")),
    )
    for bad in ("../escape/ds", "-h", "owner/bad slug", "no_slash_here", "owner/a;rm -rf"):
        with pytest.raises(ContractValidationError):
            adapter.get_job_status(bad)
    with pytest.raises(ContractValidationError):
        adapter.discover_datasets("--evil-flag")
    assert calls == []


def test_bundle_packaging_defaults_and_opt_in_guards(tmp_path: Path) -> None:
    src = tmp_path / "exp.py"
    src.write_text("print('hello deterministic')\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(argv, timeout):
        calls.append(list(argv))
        return 0, "Kernel version 1 successfully pushed.", ""

    with WalEventLedger(tmp_path / "wal.sqlite") as ld:
        adapter = KaggleProviderAdapter(
            cli_executable="kaggle-mock",
            command_runner=runner,
            state_path=tmp_path / "subs.json",
            ledger=ld,
        )
        bundle = adapter.build_kernel_bundle(
            tmp_path / "bundle",
            kernel_id="alice/aim-ultra-probe",
            title="AIM ULTRA Probe",
            code_source_path=src,
            kernel_type="script",
            dataset_sources=["owner/demo-data"],
            accelerator_id="NvidiaTeslaT4",
        )
        meta = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["enable_gpu"] is False
        assert bundle.bundle_sha256

        # Opt-in guard blocks silent push/quota spend!
        with pytest.raises(ProviderApprovalRequiredError):
            adapter.push_kernel(bundle)
        assert calls == []

        # Authorized push succeeds & records WAL event.
        r1 = adapter.push_kernel(bundle, allow_mutation=True, run=True)
        assert r1["status"] == "SUBMITTED"
        assert "--accelerator" in calls[0] and "NvidiaTeslaT4" in calls[0]

        # Duplicate submission prevented deterministically!
        r2 = adapter.push_kernel(bundle, allow_mutation=True, run=True)
        assert r2["status"] == "DUPLICATE_PREVENTED"
        assert len(calls) == 1

        # Competition submission requires BOTH flags!
        sub_csv = tmp_path / "sub.csv"
        sub_csv.write_text("id,y\n1,0\n", encoding="utf-8")
        with pytest.raises(ProviderApprovalRequiredError):
            adapter.submit_competition("demo-comp", sub_csv, "msg", allow_mutation=True, explicit_user_approval=False)
        with pytest.raises(ProviderApprovalRequiredError):
            adapter.submit_competition("demo-comp", sub_csv, "msg", allow_mutation=False, explicit_user_approval=True)
        assert len(calls) == 1
        assert ld.verify_chain_streaming()["count"] == 1


def test_quota_and_auth_errors_not_retryable(tmp_path: Path) -> None:
    atlas = FailureAtlas(tmp_path / "atlas.sqlite")
    adapter_q = KaggleProviderAdapter(
        cli_executable="kaggle-mock",
        command_runner=lambda argv, timeout: (1, "", "429 Too Many Requests: quota exceeded"),
        failure_atlas=atlas,
    )
    with pytest.raises(ProviderQuotaError) as exc_q:
        adapter_q.get_job_status("alice/job")
    assert exc_q.value.retryable is False

    adapter_a = KaggleProviderAdapter(
        cli_executable="kaggle-mock",
        command_runner=lambda argv, timeout: (1, "", "401 Unauthorized: missing token"),
        failure_atlas=atlas,
    )
    with pytest.raises(ProviderAuthError) as exc_a:
        adapter_a.get_job_status("alice/job")
    assert exc_a.value.retryable is False
    assert atlas.summary()["total"] == 2


def test_status_and_artifact_download_sha256_verification(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"

    def runner(argv, timeout):
        if argv[1:3] == ["kernels", "status"]:
            return 0, 'alice/job has status "complete"', ""
        if argv[1:3] == ["kernels", "output"]:
            dest = Path(argv[argv.index("-p") + 1])
            (dest / "metrics.json").write_text('{"score":0.91}\n', encoding="utf-8")
            return 0, "Output downloaded", ""
        raise AssertionError(f"Unexpected argv: {argv}")

    atlas = FailureAtlas(tmp_path / "atlas.sqlite")
    with WalEventLedger(tmp_path / "wal.sqlite") as ld:
        adapter = KaggleProviderAdapter(
            cli_executable="kaggle-mock",
            command_runner=runner,
            ledger=ld,
            failure_atlas=atlas,
        )
        st = adapter.get_job_status("alice/job")
        assert st.state == "complete"

        # First download computes exact SHA; verify success path.
        dl_ok = adapter.download_job_outputs("alice/job", out_dir)
        good_sha = dl_ok.files_sha256["metrics.json"]
        assert good_sha == sha256_file(out_dir / "metrics.json")

        dl_ver = adapter.download_job_outputs(
            "alice/job", out_dir, expected_sha256_map={"metrics.json": good_sha}
        )
        assert dl_ver.verified_against_expected is True

        # Tampered expected digest MUST raise TamperDetectedError & log to FailureAtlas.
        with pytest.raises(TamperDetectedError):
            adapter.download_job_outputs(
                "alice/job", out_dir, expected_sha256_map={"metrics.json": "0" * 64}
            )
        assert atlas.summary()["total"] == 1
        assert ld.verify_chain_streaming()["count"] == 2


def test_gpu_probe_parser_separates_dual_t4_and_flags_p2000() -> None:
    snippet = inspect_gpu_environment_snippet()
    assert "nvidia-smi" in snippet

    # 0 GPUs -> CPU backend, NOT GPU!
    cpu_rep = parse_gpu_probe_output(json.dumps({"gpus": []}))
    assert cpu_rep.device_count == 0
    assert cpu_rep.accelerator_verified is False
    assert cpu_rep.execution_backend == ExecutionBackendId.KAGGLE_CLOUD_CPU

    # Dual T4 sm_75 -> two separate 16 GiB devices, allow_bf16=False!
    t4_rep = parse_gpu_probe_output(
        json.dumps(
            {
                "gpus": [
                    {"index": 1, "name": "Tesla T4", "compute_cap": "7.5", "memory_total_mib": 15360, "memory_used_mib": 100, "utilization_pct": 0, "driver_version": "550"},
                    {"index": 0, "name": "Tesla T4", "compute_cap": "7.5", "memory_total_mib": 15360, "memory_used_mib": 50, "utilization_pct": 5, "driver_version": "550"},
                ]
            }
        )
    )
    assert t4_rep.device_count == 2
    assert t4_rep.execution_backend == ExecutionBackendId.KAGGLE_CLOUD_GPU
    assert [d["device_key"] for d in t4_rep.devices] == ["gpu_0", "gpu_1"]
    assert all(d["allow_bf16"] is False for d in t4_rep.devices)
    assert all(d["memory_total_mib"] == 15360.0 for d in t4_rep.devices)

    # Local P2000 warning
    p_rep = parse_gpu_probe_output(
        json.dumps(
            {"gpus": [{"index": 0, "name": "Quadro P2000", "compute_cap": "6.1", "memory_total_mib": 4096, "memory_used_mib": 120, "utilization_pct": 0, "driver_version": "550"}]}
        )
    )
    assert any("NOT a substitute for NVIDIA T4" in w for w in p_rep.warnings)


def test_kagglehub_optional_pinned_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_kh = types.SimpleNamespace(
        dataset_download=lambda handle, **kw: str(tmp_path / "ds"),
        model_download=lambda handle, **kw: str(tmp_path / "mdl"),
    )
    monkeypatch.setitem(sys.modules, "kagglehub", fake_kh)
    adapter = KaggleProviderAdapter(env={})
    res_d = adapter.download_via_kagglehub("dataset", "owner/ds/versions/1", path="train.csv", output_dir=tmp_path)
    assert res_d["handle"] == "owner/ds/versions/1"
    res_m = adapter.download_via_kagglehub("model", "google/bert/tensorFlow2/bem")
    assert res_m["resource_kind"] == "model"


def test_model_sources_validation_in_bundle(tmp_path: Path) -> None:
    src = tmp_path / "exp.py"
    src.write_text("print('ok')\n", encoding="utf-8")
    adapter = KaggleProviderAdapter(cli_executable="kaggle-mock")
    bundle = adapter.build_kernel_bundle(
        tmp_path / "bundle_ms",
        kernel_id="alice/aim-ultra-model",
        title="Model Source Bundle",
        code_source_path=src,
        kernel_type="script",
        model_sources=["qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1"],
        accelerator_id="NvidiaTeslaT4",
    )
    meta = json.loads((tmp_path / "bundle_ms" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["model_sources"] == ["qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1"]
    assert meta["enable_internet"] is False
    assert meta["is_private"] is True
    assert bundle.bundle_sha256

    for bad in ("owner/model", "owner/m/fw/var/notint", "../a/b/c/1", "-evil/m/fw/v/1"):
        with pytest.raises(ContractValidationError):
            adapter.build_kernel_bundle(
                tmp_path / "bundle_bad",
                kernel_id="alice/aim-ultra-model",
                title="Bad",
                code_source_path=src,
                kernel_type="script",
                model_sources=[bad],
            )
