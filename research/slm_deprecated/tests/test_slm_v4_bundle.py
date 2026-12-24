"""Tests for `scripts/aim_ultra/prepare_slm_v4_bundle.py` (R8-fix bundle builder)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "aim_ultra" / "prepare_slm_v4_bundle.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("prepare_slm_v4_bundle", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_extract_repo_ast_and_empirical_separation(tmp_path: Path) -> None:
    mod = _load_module()
    ast_recs, ast_stats = mod.extract_repo_ast_contract_records(REPO_ROOT)
    assert ast_stats["files_scanned"] >= 35
    assert ast_stats["records_extracted"] >= 60  # R8 only extracted 20 py AST rows due to 3 KB cap!
    assert ast_stats["secret_skipped"] == 0
    assert ast_stats["parse_errors"] == []
    assert all(r.source_id == "repo_ast_contract" for r in ast_recs)
    assert any(r.metadata.get("source_bytes", 0) > 10_000 for r in ast_recs)

    emp_recs, emp_stats = mod.extract_empirical_verified_records(REPO_ROOT)
    assert emp_stats["records_extracted"] >= 9  # 5 summaries + 4 V3 rescored variants!
    assert all(r.source_id == "empirical_verified" for r in emp_recs)
    # MINOR-4: Every emitted completion must parse cleanly as valid JSON (never mid-JSON sliced!)
    for rec in ast_recs + emp_recs:
        json.loads(rec.completion)

    # Full bundle (skip archive to stay fast here; separate test checks archive!)
    manifest = mod.build_slm_v4_bundle(REPO_ROOT, tmp_path / "bundle", export_source=False)
    assert manifest["populations_strictly_separated"] is True
    assert manifest["synthetic_drills_mixed_in"] is False
    assert manifest["kaggle_push_performed"] is False
    for pop in ("repo_ast_contract", "empirical_verified"):
        pm = manifest["populations"][pop]
        assert pm["overlap_count"] == 0
        assert pm["leakage_audit_passed"] is True
        assert pm["split_counts"]["train"] >= 1
        assert pm["split_counts"]["validation"] >= 1
        assert pm["split_counts"]["heldout_test"] >= 1

    # Verify R9 helper forbids DataParallel and supports batched left-padded chunking
    helper_path = tmp_path / "bundle" / "r9_helpers" / "slm_r9_helpers.py"
    hspec = importlib.util.spec_from_file_location("slm_r9_helpers", helper_path)
    assert hspec is not None and hspec.loader is not None
    hmod = importlib.util.module_from_spec(hspec)
    sys.modules[hspec.name] = hmod
    hspec.loader.exec_module(hmod)

    p_single = hmod.choose_training_topology(device_count=2, compute_capability="7.5", target_global_batch=16, micro_batch_size=2)
    assert p_single.use_data_parallel is False
    assert p_single.mode == "single_gpu_grad_accum"
    assert p_single.dtype == "fp16"

    p_ddp = hmod.choose_training_topology(device_count=2, compute_capability="7.5", target_global_batch=16, micro_batch_size=2, prefer_ddp=True)
    assert p_ddp.use_data_parallel is False
    assert p_ddp.mode == "ddp_torchrun"
    assert p_ddp.effective_global_batch == 16
    assert p_ddp.dtype == "fp16"

    # MINOR-1/7: Pascal sm_61 -> fp16, Ampere+ sm_80 -> bf16, malformed CC rejected!
    assert hmod.choose_training_topology(device_count=1, compute_capability="6.1").dtype == "fp16"
    assert hmod.choose_training_topology(device_count=1, compute_capability="8.0").dtype == "bf16"
    assert hmod.choose_training_topology(device_count=0, compute_capability="8.0").dtype == "fp32"
    for bad_cc in ("-1.0", "8.0.1", "abc", "", "8abc"):
        try:
            hmod.choose_training_topology(device_count=1, compute_capability=bad_cc)
            raise AssertionError(f"Expected ValueError for compute_capability={bad_cc!r}")
        except ValueError:
            pass

    # MINOR-6: evaluate_generation_batched restores pad_token_id=None & sets padding_side='left' even if None
    import contextlib, types

    class _FakeTensor:
        def __init__(self, rows):
            self.rows = rows
            self.shape = (len(rows), len(rows[0]) if rows else 0)
        def to(self, _dev):
            return self
        def __iter__(self):
            return iter(self.rows)

    class _FakeTok:
        def __init__(self):
            self.padding_side = None
            self.pad_token_id = None
            self.eos_token_id = 2
            self.model_max_length = True  # bool must be ignored (default 2048)!
            self.seen_max_len = None
        def __call__(self, batch, return_tensors, padding, truncation, max_length):
            assert self.padding_side == "left"
            assert self.pad_token_id == 2
            self.seen_max_len = max_length
            return {"input_ids": _FakeTensor([[1, 2]] * len(batch))}
        def decode(self, ids, skip_special_tokens=True):
            return f"ok:{len(ids)}"

    class _FakeModel:
        def eval(self):
            return self
        def generate(self, input_ids, max_new_tokens, do_sample, pad_token_id):
            return [row + [9, 9] for row in input_ids]

    fake_torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    orig_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        ft = _FakeTok()
        outs = hmod.evaluate_generation_batched(["a", "b", "c"], tokenizer=ft, model=_FakeModel(), batch_size=2)
        assert outs == ["ok:2", "ok:2", "ok:2"]
        assert ft.seen_max_len == 2048
        assert ft.padding_side is None
        assert ft.pad_token_id is None
    finally:
        if orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = orig_torch

    batches = hmod.iter_prompt_batches([f"p{i}" for i in range(19)], batch_size=8)
    assert [len(b) for b in batches] == [8, 8, 3]


def test_secret_scanner_and_source_archive_provenance(tmp_path: Path) -> None:
    mod = _load_module()
    assert mod._contains_secret("token = '" + "ghp_" + "1234567890abcdefghij1234'") is not None
    assert mod._contains_secret("KGAT_" + "0123456789abcdef0123") is not None
    assert mod._contains_secret("sk-" + "1234567890abcdefghij1234") is not None
    assert mod._contains_secret("sk-" + "proj-1234567890_abcdef123456") is not None
    assert mod._contains_secret("Authorization: " + "Bearer " + "abcdef0123456789abcdef") is not None
    assert mod._contains_secret("clean code without credentials") is None

    for bad_ref in ("--option-injection", "../../etc/passwd", "HEAD..HEAD"):
        try:
            mod.export_verified_source_archive(REPO_ROOT, tmp_path / "bad_ref", ref=bad_ref)
            raise AssertionError(f"Expected ValueError on unsafe git ref {bad_ref!r}")
        except ValueError:
            pass

    # Use temp git repo if WSL2 sees a Windows-style worktree `.git` pointer on `/mnt/c`.
    repo_to_archive = REPO_ROOT
    try:
        mod._git_output(REPO_ROOT, ["rev-parse", "--verify", "HEAD^{commit}"])
    except RuntimeError:
        import subprocess
        mini = tmp_path / "mini_repo"
        mini.mkdir()
        (mini / "hello.txt").write_text("hi\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(mini), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(mini), "config", "user.email", "test@local"], check=True)
        subprocess.run(["git", "-C", str(mini), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(mini), "add", "hello.txt"], check=True)
        subprocess.run(["git", "-C", str(mini), "commit", "-q", "-m", "init"], check=True)
        repo_to_archive = mini

    prov = mod.export_verified_source_archive(repo_to_archive, tmp_path / "src_out", ref="HEAD")
    assert len(prov["resolved_commit_sha"]) == 40
    assert prov["never_fallback_to_879f984"] is True
    arch = tmp_path / "src_out" / prov["archive_filename"]
    assert arch.is_file()
    with tarfile.open(arch, "r:gz") as tf:
        names = tf.getnames()
    if repo_to_archive == REPO_ROOT:
        assert any(n.endswith("src/amde/aim_ultra/ir.py") for n in names)
    else:
        assert "hello.txt" in names
    assert json.loads((tmp_path / "src_out" / "SOURCE_PROVENANCE.json").read_text(encoding="utf-8"))["archive_sha256"] == prov["archive_sha256"]
