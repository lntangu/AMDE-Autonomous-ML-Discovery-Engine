"""Single-shot reproducible VCFE v2 blind holdout evaluation runner (G24).

DO NOT EXECUTE until G23 independent design review passes with 0 open CRITICAL/HIGH findings
and docs/research/VCFE_V2_PREREGISTRATION.md is frozen & hashed.

Closes ALL G17 & G23 persistence/custody defects:
- Runs strictly HOLDOUT_METHODS_V2 (11 frozen methods; dev-only eig_cost/voi excluded).
- Persists EXACT scored certificates for ALL 10 non-oracle methods in a SINGLE pass (zero double execution).
- Persists vault_custody_receipt.json (hash-checked SealedHoldoutVault audit log; raw hidden blob stays out of public git).
- Persists per_family_scores.json + per_case_public_results.jsonl (zero hidden labels).
- Runs offline replay strictly from persisted store + ledger + cross-checks per_case_public_results.jsonl.
- Enforces regex DRAFT lock, non-empty out_dir refusal, externalized salt >= 16 chars (rejects public literals),
  thread-cap <= 4 check, peak OS RSS <= 2048 MiB assertion, and LF-only bytes across all outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from amde.aim_ultra.contracts import AuthorityRole, sha256_bytes, utc_now_iso
from amde.aim_ultra.data import SealedHoldoutVault
from amde.aim_ultra.evidence import AppendOnlyEventLedger, ArtifactStore
from amde.aim_ultra.resources import THREAD_LIMIT_ENV_VARS, probe_host_resources
from amde.aim_ultra.vcfe_v2 import (
    DEV_FAMILIES_V2,
    HOLDOUT_FAMILIES_V2,
    HOLDOUT_METHODS_V2,
    build_vcfe_suite_v2,
    evaluate_vcfe_v2_benchmark,
    replay_vcfe_v2_from_store,
    suite_manifest_sha256_v2,
)
from amde.aim_ultra.vcfe_v2.benchmark import HiddenCaseSpecV2

_FORBIDDEN_PUBLIC_SALTS: frozenset[str] = frozenset(
    {"vcfe-blind-salt-v1", "vcfe-v2-blind-salt-20261219", "vcfe-v2-dev-salt-public"}
)
_DEV_SALT_PUBLIC = "vcfe-v2-dev-salt-public"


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


def _validate_prereg_frozen(prereg_text: str) -> None:
    if re.search(r"status[\s:\*`]+draft\b", prereg_text, flags=re.IGNORECASE):
        raise RuntimeError("Refusing to open v2 holdout while VCFE_V2_PREREGISTRATION.md is marked DRAFT!")


def _validate_and_cap_threads(env: dict[str, str] | None = None) -> dict[str, str]:
    target_env = os.environ if env is None else env
    thread_env: dict[str, str] = {}
    for k in THREAD_LIMIT_ENV_VARS:
        raw = target_env.get(k, "").strip()
        if not raw:
            raise RuntimeError(f"Thread env {k} must be explicitly set to an integer in 1..4 before importing numpy/running eval")
        try:
            n = int(raw)
        except ValueError as exc:
            raise RuntimeError(f"Thread env {k}={raw!r} is not a valid integer in 1..4") from exc
        if n < 1 or n > 4:
            raise RuntimeError(f"Thread env {k}={n} exceeds global cap 1..4")
        thread_env[k] = str(n)
    return thread_env


def _validate_out_dir_empty(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"Output dir {out_dir} is non-empty. Refusing run/retry to uphold single-shot policy.")


def _validate_holdout_salt(raw: str) -> str:
    salt = raw.strip()
    if len(salt) < 16 or salt in _FORBIDDEN_PUBLIC_SALTS:
        raise RuntimeError("VCFE_V2_HOLDOUT_SALT must be >= 16 chars and must not equal a public/default literal.")
    return salt


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    prereg_path = repo_root / "docs" / "research" / "VCFE_V2_PREREGISTRATION.md"
    if not prereg_path.exists():
        raise FileNotFoundError(f"Missing frozen v2 preregistration: {prereg_path}")
    _validate_prereg_frozen(prereg_path.read_text(encoding="utf-8"))

    out_dir = repo_root / "docs" / "research" / "vcfe_v2_evidence"
    _validate_out_dir_empty(out_dir)

    host = probe_host_resources(repo_root)
    if host.free_ram_gib < 6.0:
        raise RuntimeError(f"Free RAM {host.free_ram_gib:.2f} GiB below 6.0 GiB floor")

    # Enforce global thread cap 1..4 explicitly (reject unset or non-integer vars!).
    thread_env = _validate_and_cap_threads()

    holdout_salt = _validate_holdout_salt(os.environ.get("VCFE_V2_HOLDOUT_SALT", ""))
    salt_sha = sha256_bytes(holdout_salt.encode("utf-8"))
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    commit_sha = _git_head(repo_root)
    assert set(DEV_FAMILIES_V2).isdisjoint(HOLDOUT_FAMILIES_V2)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    dev_specs = build_vcfe_suite_v2(split="dev", master_seed=20261220, salt=_DEV_SALT_PUBLIC)
    dev_res = evaluate_vcfe_v2_benchmark(
        dev_specs,
        methods=HOLDOUT_METHODS_V2,
        seed=20261220,
        boot_reps=10000,
        sign_flip_reps=100000,
        random_repeats=5,
    )

    try:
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

            # Single-pass evaluation persisting ALL 10 non-oracle methods (incl. synthetic ERROR certs; rep 0 for stochastic baselines).
            store = ArtifactStore(out_dir / "artifact_store")
            ledger_path = out_dir / "vcfe_v2_event_ledger.jsonl"
            ledger = AppendOnlyEventLedger(ledger_path)
            ho_res = evaluate_vcfe_v2_benchmark(
                ho_specs,
                methods=HOLDOUT_METHODS_V2,
                seed=20261220,
                boot_reps=10000,
                sign_flip_reps=100000,
                random_repeats=5,
                artifact_store=store,
                ledger=ledger,
            )

            # Write non-leaky per_case_public_results.jsonl from EXACT scored certs (excluding oracle_upper_bound!).
            non_oracle_count = len([m for m in HOLDOUT_METHODS_V2 if m != "oracle_upper_bound"])
            expected_events = non_oracle_count * ho_res["n_oracle_valid"]
            pub_rows: dict[str, dict[str, Any]] = {}
            pub_lines: list[str] = []
            for meth, cert_list in ho_res["certificates"].items():
                if meth == "oracle_upper_bound":
                    continue
                for cert in cert_list:
                    if cert.evidence_pointer is None:
                        raise RuntimeError(f"Missing evidence_pointer for scored cert {cert.certificate_id}")
                    rec = {
                        "certificate_id": cert.certificate_id,
                        "case_token": cert.case_token,
                        "method": cert.method,
                        "status": cert.status,
                        "predicted_causes": list(cert.predicted_causes),
                        "abstained": cert.abstained,
                        "confidence": cert.confidence,
                        "artifact_sha256": cert.evidence_pointer.artifact_sha256,
                        "ledger_seq": cert.evidence_pointer.ledger_seq,
                    }
                    pub_rows[cert.evidence_pointer.artifact_sha256] = rec
                    pub_lines.append(json.dumps(rec, sort_keys=True))
            (out_dir / "per_case_public_results.jsonl").write_bytes(("\n".join(pub_lines) + "\n").encode("utf-8"))

            # Offline replay strictly from persisted store + ledger + full cross-check vs per_case_public_results.jsonl!
            ledger_check = ledger.verify_chain(require_anchor=True)
            raw_ledger_rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            offline_ok = 0
            offline_fail: list[dict[str, Any]] = []
            for row in raw_ledger_rows:
                asha = row["payload"]["artifact_sha256"]
                rep = replay_vcfe_v2_from_store(asha, row, store)
                if rep["outcome"] == "VERIFIED_OFFLINE_MATCH":
                    pub = pub_rows.get(asha)
                    stored = store.get_json(asha)
                    if (
                        pub is None
                        or pub["certificate_id"] != stored.get("certificate_id")
                        or pub["case_token"] != stored.get("case_token")
                        or pub["method"] != stored.get("method")
                        or pub["status"] != stored.get("status")
                        or pub["predicted_causes"] != stored.get("predicted_causes")
                        or pub["abstained"] != stored.get("abstained")
                        or pub["confidence"] != stored.get("confidence")
                        or pub["ledger_seq"] != row.get("seq")
                    ):
                        offline_fail.append({"certificate_id": rep["certificate_id"], "outcome": "PUBLIC_JSONL_MISMATCH"})
                    else:
                        offline_ok += 1
                else:
                    offline_fail.append(rep)

        peak_rss = ho_res["peak_rss_mib"]
        if peak_rss is not None and peak_rss > 2048.0:
            raise RuntimeError(f"Peak RSS {peak_rss} MiB exceeded 2048 MiB preregistered limit")
        if not ledger_check["valid"]:
            raise RuntimeError(f"Ledger integrity check failed: {ledger_check}")
        if len(raw_ledger_rows) != expected_events or len(pub_rows) != expected_events:
            raise RuntimeError(
                f"Persisted event count mismatch: ledger={len(raw_ledger_rows)}, pub={len(pub_rows)}, expected={expected_events}"
            )
        if offline_fail or offline_ok != expected_events:
            raise RuntimeError(f"Offline replay failed: ok={offline_ok}/{expected_events}, fails={offline_fail[:5]}")
    except Exception as exc:
        _write_lf_json(
            out_dir / "FAILED_RUN.json",
            {"failed_at": utc_now_iso(), "error": f"{type(exc).__name__}: {exc}", "code_commit_sha": commit_sha},
        )
        raise

    _write_lf_json(out_dir / "per_family_scores.json", ho_res["per_family_scores"])
    gen_gaps = {
        m: round(float(dev_res["metrics"][m]["family_mean_eca"]) - float(ho_res["metrics"][m]["family_mean_eca"]), 6)
        for m in HOLDOUT_METHODS_V2
    }
    summary = {
        "protocol_id": "vcfe-blind-prereg-v2",
        "generated_at": utc_now_iso(),
        "code_commit_sha": commit_sha,
        "preregistration_path": "docs/research/VCFE_V2_PREREGISTRATION.md",
        "preregistration_sha256": prereg_sha,
        "holdout_salt_sha256": salt_sha,
        "dev_salt_public": _DEV_SALT_PUBLIC,
        "sealed_holdout_manifest_sha256": ho_manifest_sha,
        "sealed_holdout_blob_sha256": seal_sha,
        "vault_remaining_quota_after_eval": remaining,
        "methods_evaluated": list(HOLDOUT_METHODS_V2),
        "random_repeats": 5,
        "tau_abstain": 0.55,
        "pair_parsimony": 0.55,
        "stopping_threshold": 0.96,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "thread_env": thread_env,
        "free_ram_gib_at_start": host.free_ram_gib,
        "peak_rss_mib": peak_rss,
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
        "note": (
            "Raw hidden ground-truth specs stay excluded from public outputs. "
            "Stochastic baselines (random_prior, vcfe_v2_gde_rand) average metrics over R=5 repeats and persist "
            "rep 0 certificates as the audit sample. If n_oracle_excluded > 0, holdout_summary.oracle_invalid_reasons "
            "lists excluded cases' metadata solely for pre-scoring exclusion auditability."
        ),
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
            "dev_salt_public": _DEV_SALT_PUBLIC,
            "sealed_holdout_manifest_sha256": ho_manifest_sha,
            "master_seed": 20261220,
            "boot_reps": 10000,
            "sign_flip_reps": 100000,
            "random_repeats": 5,
            "tau_abstain": 0.55,
            "pair_parsimony": 0.55,
            "stopping_threshold": 0.96,
            "thread_env": thread_env,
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
