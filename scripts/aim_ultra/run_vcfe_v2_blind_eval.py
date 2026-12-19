"""Single-shot reproducible VCFE v2 blind holdout evaluation runner (G24).

DO NOT EXECUTE until G23 independent design review passes with 0 open CRITICAL/HIGH findings
and docs/research/VCFE_V2_PREREGISTRATION.md is frozen & hashed.

Fixes ALL v1 custody & persistence defects:
- Persists content-addressed ArtifactStore blobs under docs/research/vcfe_v2_evidence/artifact_store/.
- Persists vault_custody_receipt.json (hash-checked SealedHoldoutVault audit log; raw hidden blob stays out of public git).
- Persists per_family_scores.json + per_case_public_results.jsonl (zero ground-truth labels) for LOFO/secondary audit.
- Runs offline replay strictly from persisted store + ledger (ZERO re-execution of VCFE!).
- Writes ALL JSON/JSONL/manifest/SHA256SUMS files strictly with LF bytes (no CRLF cross-platform checksum breakage!).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from amde.aim_ultra.contracts import AuthorityRole, sha256_bytes, utc_now_iso
from amde.aim_ultra.data import SealedHoldoutVault
from amde.aim_ultra.evidence import AppendOnlyEventLedger, ArtifactStore
from amde.aim_ultra.resources import probe_host_resources
from amde.aim_ultra.vcfe_v2 import (
    ALL_METHODS_V2,
    DEV_FAMILIES_V2,
    HOLDOUT_FAMILIES_V2,
    build_vcfe_suite_v2,
    evaluate_vcfe_v2_benchmark,
    replay_vcfe_v2_from_store,
    run_vcfe_v2_method,
    suite_manifest_sha256_v2,
    validate_suite_v2,
)
from amde.aim_ultra.vcfe_v2.benchmark import BlindCaseHandleV2, HiddenCaseSpecV2


def _write_lf_json(path: Path, obj: Any) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256_bytes(data)


def _git_head(repo_root: Path) -> str:
    proc = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _spec_to_json(s: HiddenCaseSpecV2) -> dict[str, Any]:
    return {
        "case_token": s.case_token,
        "family": s.family,
        "split": s.split,
        "seed": s.seed,
        "ground_truth_causes": list(s.ground_truth_causes),
        "category": s.category,
        "allowed_interventions": list(s.allowed_interventions),
        "intervention_budget": s.intervention_budget,
        "twin_causes": list(s.twin_causes),
        "lr_fault_direction": s.lr_fault_direction,
        "alias_baseline_override": s.alias_baseline_override,
    }


def _spec_from_json(d: dict[str, Any]) -> HiddenCaseSpecV2:
    return HiddenCaseSpecV2(
        case_token=str(d["case_token"]),
        family=str(d["family"]),
        split=str(d["split"]),
        seed=int(d["seed"]),
        ground_truth_causes=tuple(d["ground_truth_causes"]),
        category=str(d["category"]),
        allowed_interventions=tuple(d["allowed_interventions"]),
        intervention_budget=int(d["intervention_budget"]),
        twin_causes=tuple(d["twin_causes"]),
        lr_fault_direction=str(d["lr_fault_direction"]),
        alias_baseline_override=d.get("alias_baseline_override"),
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    prereg_path = repo_root / "docs" / "research" / "VCFE_V2_PREREGISTRATION.md"
    if not prereg_path.exists():
        raise FileNotFoundError(f"Missing frozen v2 preregistration: {prereg_path}")
    prereg_text = prereg_path.read_text(encoding="utf-8")
    if "**Status:** **DRAFT**" in prereg_text:
        raise RuntimeError("Refusing to open v2 holdout while VCFE_V2_PREREGISTRATION.md is still DRAFT!")

    out_dir = repo_root / "docs" / "research" / "vcfe_v2_evidence"
    if (out_dir / "vcfe_v2_blind_eval_summary.json").exists():
        raise RuntimeError(f"v2 summary already exists at {out_dir}. Refusing rerun to uphold single-shot policy.")
    out_dir.mkdir(parents=True, exist_ok=True)

    host = probe_host_resources(repo_root)
    if host.free_ram_gib < 6.0:
        raise RuntimeError(f"Free RAM {host.free_ram_gib:.2f} GiB below 6.0 GiB floor")

    holdout_salt = os.environ.get("VCFE_V2_HOLDOUT_SALT", "").strip()
    if not holdout_salt:
        raise RuntimeError("Set VCFE_V2_HOLDOUT_SALT env var (externalized custodian salt required for v2 blind holdout)")
    salt_sha = sha256_bytes(holdout_salt.encode("utf-8"))
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    commit_sha = _git_head(repo_root)
    assert set(DEV_FAMILIES_V2).isdisjoint(HOLDOUT_FAMILIES_V2)

    t0 = time.perf_counter()
    dev_specs = build_vcfe_suite_v2(split="dev", master_seed=20261220, salt="vcfe-v2-dev-salt-public")
    dev_res = evaluate_vcfe_v2_benchmark(dev_specs, methods=ALL_METHODS_V2, seed=20261220, boot_reps=10000, sign_flip_reps=100000)

    # Seal blind holdout; persist custody receipt JSON (excluding raw hidden blob from public repo!).
    with tempfile.TemporaryDirectory(prefix="amde_vcfe_v2_vault_") as vault_tmp:
        vault = SealedHoldoutVault(Path(vault_tmp), max_access_per_key=1)
        ho_raw = build_vcfe_suite_v2(split="holdout", master_seed=20261220, salt=holdout_salt)
        ho_manifest_sha = suite_manifest_sha256_v2(ho_raw)
        seal_sha = vault.seal(
            "vcfe_holdout_v2",
            {"manifest_sha256": ho_manifest_sha, "cases": [_spec_to_json(s) for s in ho_raw]},
            role=AuthorityRole.HOLDOUT_CUSTODIAN,
        )
        opened = vault.access("vcfe_holdout_v2", role=AuthorityRole.VERIFIER, purpose="g24_preregistered_single_shot_v2")
        ho_specs = [_spec_from_json(x) for x in opened["cases"]]
        remaining = vault.remaining_quota("vcfe_holdout_v2")
        assert remaining == 0
        vault_state_text = (Path(vault_tmp) / ".sealed_access.json").read_text(encoding="utf-8")
        _write_lf_json(out_dir / "vault_custody_receipt.json", json.loads(vault_state_text))

        ho_res = evaluate_vcfe_v2_benchmark(ho_specs, methods=ALL_METHODS_V2, seed=20261220, boot_reps=10000, sign_flip_reps=100000)

        # Persist content-addressed certificate blobs & ledger for offline replay (NO re-running VCFE!).
        store_dir = out_dir / "artifact_store"
        store = ArtifactStore(store_dir)
        ledger_path = out_dir / "vcfe_v2_event_ledger.jsonl"
        ledger = AppendOnlyEventLedger(ledger_path)

        valid_ho, _ = validate_suite_v2(ho_specs)
        persisted_methods = ("vcfe_v2_gde_eig", "vcfe_v1_frozen", "dynamic_rule_probes", "static_rule_probes")
        pub_lines: list[str] = []
        for idx, spec in enumerate(valid_ho):
            for meth in persisted_methods:
                cert = run_vcfe_v2_method(meth, BlindCaseHandleV2(spec), rng_seed=20261220 + idx, artifact_store=store, ledger=ledger)
                assert cert.evidence_pointer is not None
                # Public non-leaky record: zero ground_truth_causes, family, category, or twin!
                pub_lines.append(
                    json.dumps(
                        {
                            "certificate_id": cert.certificate_id,
                            "case_token": cert.case_token,
                            "method": cert.method,
                            "predicted_causes": list(cert.predicted_causes),
                            "abstained": cert.abstained,
                            "confidence": cert.confidence,
                            "artifact_sha256": cert.evidence_pointer.artifact_sha256,
                            "ledger_seq": cert.evidence_pointer.ledger_seq,
                        },
                        sort_keys=True,
                    )
                )
        (out_dir / "per_case_public_results.jsonl").write_bytes(("\n".join(pub_lines) + "\n").encode("utf-8"))

        ledger_check = ledger.verify_chain(require_anchor=True)
        raw_ledger_rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        offline_ok = 0
        offline_fail: list[dict[str, Any]] = []
        for row in raw_ledger_rows:
            rep = replay_vcfe_v2_from_store(row["payload"]["artifact_sha256"], row, store)
            if rep["outcome"] == "VERIFIED_OFFLINE_MATCH":
                offline_ok += 1
            else:
                offline_fail.append(rep)

    # Persist per-family vectors (enables independent LOFO sensitivity checks!).
    _write_lf_json(out_dir / "per_family_scores.json", ho_res["per_family_scores"])

    gen_gaps = {
        m: round(float(dev_res["metrics"][m]["family_mean_eca"]) - float(ho_res["metrics"][m]["family_mean_eca"]), 6)
        for m in ALL_METHODS_V2
    }
    summary = {
        "protocol_id": "vcfe-blind-prereg-v2",
        "generated_at": utc_now_iso(),
        "code_commit_sha": commit_sha,
        "preregistration_path": "docs/research/VCFE_V2_PREREGISTRATION.md",
        "preregistration_sha256": prereg_sha,
        "holdout_salt_sha256": salt_sha,
        "sealed_holdout_manifest_sha256": ho_manifest_sha,
        "sealed_holdout_blob_sha256": seal_sha,
        "vault_remaining_quota_after_eval": remaining,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "free_ram_gib_at_start": host.free_ram_gib,
        "peak_rss_mib": ho_res["peak_rss_mib"],
        "peak_rss_source": ho_res["peak_rss_source"],
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
        "dev_summary": {k: v for k, v in dev_res.items() if k not in ("certificates", "per_family_scores")},
        "holdout_summary": {k: v for k, v in ho_res.items() if k not in ("certificates", "per_family_scores")},
        "generalization_gap_dev_minus_holdout_family_eca": gen_gaps,
        "offline_replay_verification": {
            "n_events_verified": len(raw_ledger_rows),
            "verified_offline_match_count": offline_ok,
            "mismatch_count": len(offline_fail),
            "mismatches": offline_fail,
            "ledger_chain_valid": ledger_check["valid"],
            "ledger_head_sha256": ledger_check["head_sha256"],
        },
    }
    _write_lf_json(out_dir / "vcfe_v2_blind_eval_summary.json", summary)
    _write_lf_json(
        out_dir / "replay_manifest.json",
        {
            "schema_version": "4.0.0",
            "command": "VCFE_V2_HOLDOUT_SALT=<custodian_secret> PYTHONPATH=src python scripts/aim_ultra/run_vcfe_v2_blind_eval.py",
            "code_commit_sha": commit_sha,
            "preregistration_sha256": prereg_sha,
            "holdout_salt_sha256": salt_sha,
            "sealed_holdout_manifest_sha256": ho_manifest_sha,
            "master_seed": 20261220,
            "boot_reps": 10000,
            "sign_flip_reps": 100000,
            "python_version": sys.version,
            "numpy_version": np.__version__,
        },
    )
    sums: list[str] = []
    for p in sorted(out_dir.rglob("*"), key=lambda x: x.as_posix()):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(out_dir).as_posix()
            sums.append(f"{sha256_bytes(p.read_bytes())}  {rel}")
    (out_dir / "SHA256SUMS.txt").write_bytes(("\n".join(sums) + "\n").encode("utf-8"))
    print(f"WROTE {out_dir}")
    print(f"holdout oracle: {ho_res['n_oracle_valid']}/{ho_res['n_total_generated']} | offline_replay: {offline_ok}/{len(raw_ledger_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
