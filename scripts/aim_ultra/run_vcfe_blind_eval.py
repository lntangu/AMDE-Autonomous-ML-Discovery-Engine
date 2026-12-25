"""Single-shot reproducible VCFE blind holdout evaluation runner (G15).

Freezes preregistration hash, seals holdout manifest via SealedHoldoutVault(max_access_per_key=1),
accesses holdout exactly once as VERIFIER, evaluates all 10 methods at strict parity, replays every
vcfe_mvi certificate independently, verifies AppendOnlyEventLedger integrity, and writes non-leaky
public evidence artifacts plus SHA256SUMS.txt.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

from amde.aim_ultra.contracts import AuthorityRole, sha256_bytes, sha256_canonical, strict_canonical_json, utc_now_iso
from amde.aim_ultra.data import SealedHoldoutVault
from amde.aim_ultra.evidence import AppendOnlyEventLedger, ArtifactStore
from amde.aim_ultra.resources import probe_host_resources, sample_process_memory_mib
from amde.aim_ultra.vcfe import (
    ALL_METHODS,
    DEV_FAMILIES,
    HOLDOUT_FAMILIES,
    build_vcfe_suite,
    evaluate_vcfe_benchmark,
    replay_vcfe_certificate,
    run_vcfe_method,
    validate_suite_independently,
)
from amde.aim_ultra.vcfe.benchmark import BlindCaseHandle, HiddenCaseSpec, suite_manifest_sha256


def _git_head(repo_root: Path) -> str:
    proc = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _spec_to_json(s: HiddenCaseSpec) -> dict[str, Any]:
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
    }


def _spec_from_json(d: dict[str, Any]) -> HiddenCaseSpec:
    return HiddenCaseSpec(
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
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    prereg_path = repo_root / "docs" / "research" / "VCFE_PREREGISTRATION.md"
    if not prereg_path.exists():
        raise FileNotFoundError(f"Missing frozen preregistration: {prereg_path}")
    out_dir = repo_root / "docs" / "research" / "vcfe_evidence"
    if out_dir.exists() and (out_dir / "vcfe_blind_eval_summary.json").exists():
        raise RuntimeError(
            f"Blind holdout summary already exists at {out_dir}. Refusing automatic re-run to uphold anti-peeking rule."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check RAM floor (>= 6 GiB free) before running evaluation
    host_state = probe_host_resources(repo_root)
    free_ram_gib = host_state.free_ram_gib
    if free_ram_gib < 6.0:
        raise RuntimeError(f"Free physical RAM {free_ram_gib:.2f} GiB below required 6.0 GiB floor")

    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    commit_sha = _git_head(repo_root)
    assert set(DEV_FAMILIES).isdisjoint(set(HOLDOUT_FAMILIES))

    t0 = time.perf_counter()
    dev_specs = build_vcfe_suite(split="dev", master_seed=20261219, salt="vcfe-dev-salt-v1")
    dev_res = evaluate_vcfe_benchmark(dev_specs, methods=ALL_METHODS, seed=20261219, boot_reps=10000)

    # Seal blind holdout in an ephemeral custodian directory outside the public artifact bundle!
    with tempfile.TemporaryDirectory(prefix="amde_vcfe_sealed_vault_") as vault_tmp:
        vault = SealedHoldoutVault(Path(vault_tmp), max_access_per_key=1)
        ho_specs_raw = build_vcfe_suite(split="holdout", master_seed=20261219, salt="vcfe-blind-salt-v1")
        ho_manifest_sha = suite_manifest_sha256(ho_specs_raw)
        seal_sha = vault.seal(
            "vcfe_holdout_v1",
            {"manifest_sha256": ho_manifest_sha, "cases": [_spec_to_json(s) for s in ho_specs_raw]},
            role=AuthorityRole.HOLDOUT_CUSTODIAN,
        )
        # Single-shot blind holdout access as VERIFIER
        opened = vault.access("vcfe_holdout_v1", role=AuthorityRole.VERIFIER, purpose="g15_preregistered_single_shot_eval")
        ho_specs = [_spec_from_json(x) for x in opened["cases"]]
        remaining_after = vault.remaining_quota("vcfe_holdout_v1")
        assert remaining_after == 0
        vault_audit = vault.audit_log()

        ho_res = evaluate_vcfe_benchmark(ho_specs, methods=ALL_METHODS, seed=20261219, boot_reps=10000)

        # Independently bind and replay EVERY vcfe_mvi certificate on holdout via ArtifactStore + AppendOnlyEventLedger
        valid_ho, _ = validate_suite_independently(ho_specs)
        store_dir = out_dir / "artifact_store_tmp"
        with tempfile.TemporaryDirectory(prefix="amde_vcfe_replay_store_") as store_tmp:
            store = ArtifactStore(Path(store_tmp) / "store")
            ledger_path = out_dir / "vcfe_event_ledger.jsonl"
            if ledger_path.exists():
                ledger_path.unlink()
            ledger = AppendOnlyEventLedger(ledger_path)
            replay_matches = 0
            replay_mismatches: list[dict[str, Any]] = []
            for idx, spec in enumerate(valid_ho):
                cert = run_vcfe_method(
                    "vcfe_mvi",
                    BlindCaseHandle(spec),
                    rng_seed=20261219 + idx,
                    artifact_store=store,
                    ledger=ledger,
                )
                rep = replay_vcfe_certificate(cert, spec, artifact_store=store)
                if rep["outcome"] == "VERIFIED_MATCH":
                    replay_matches += 1
                else:
                    replay_mismatches.append(rep)
            ledger_check = ledger.verify_chain()

        # Generalization gaps (dev - holdout) on exact-cause accuracy
        gen_gaps = {
            m: round(
                float(dev_res["metrics"][m]["family_mean_eca"]) - float(ho_res["metrics"][m]["family_mean_eca"]),
                6,
            )
            for m in ALL_METHODS
        }

        # Preregistration threshold evaluation (purely factual, zero spin!)
        hm = ho_res["metrics"]
        comps = ho_res["paired_family_comparisons"]
        rss_now, commit_now, _ = sample_process_memory_mib()
        peak_rss = max(x for x in (dev_res["peak_rss_mib"], ho_res["peak_rss_mib"], rss_now) if x is not None)

        # Extra comparisons vs majority_prior and random_prior for Threshold #3
        summary: dict[str, Any] = {
            "protocol_id": "vcfe-blind-prereg-v1",
            "generated_at": utc_now_iso(),
            "code_commit_sha": commit_sha,
            "preregistration_path": "docs/research/VCFE_PREREGISTRATION.md",
            "preregistration_sha256": prereg_sha,
            "python_version": sys.version,
            "platform": platform.platform(),
            "sealed_holdout_manifest_sha256": ho_manifest_sha,
            "sealed_holdout_blob_sha256": seal_sha,
            "vault_remaining_quota_after_eval": remaining_after,
            "vault_audit_actions": [e["action"] for e in vault_audit],
            "free_ram_gib_at_start": round(free_ram_gib, 3) if free_ram_gib is not None else None,
            "peak_rss_mib": round(peak_rss, 3),
            "total_wall_seconds": round(time.perf_counter() - t0, 3),
            "dev_summary": {
                "n_total_generated": dev_res["n_total_generated"],
                "n_oracle_valid": dev_res["n_oracle_valid"],
                "n_oracle_excluded": dev_res["n_oracle_excluded"],
                "oracle_invalid_reasons": dev_res["oracle_invalid_reasons"],
                "n_families": len(dev_res["families"]),
                "metrics": dev_res["metrics"],
            },
            "holdout_summary": {
                "n_total_generated": ho_res["n_total_generated"],
                "n_oracle_valid": ho_res["n_oracle_valid"],
                "n_oracle_excluded": ho_res["n_oracle_excluded"],
                "oracle_invalid_reasons": ho_res["oracle_invalid_reasons"],
                "n_families": len(ho_res["families"]),
                "metrics": ho_res["metrics"],
                "paired_family_comparisons": comps,
            },
            "generalization_gap_dev_minus_holdout_family_eca": gen_gaps,
            "replay_verification": {
                "method": "vcfe_mvi",
                "n_certificates_replayed": len(valid_ho),
                "verified_match_count": replay_matches,
                "mismatch_count": len(replay_mismatches),
                "mismatches": replay_mismatches,
                "ledger_chain_valid": ledger_check["valid"],
                "ledger_event_count": ledger_check["count"],
                "ledger_head_sha256": ledger_check["head_sha256"],
            },
            "preregistered_checks": {
                "oracle_100pct_valid_holdout": ho_res["n_oracle_excluded"] == 0,
                "vcfe_beats_symptom_heuristic_holm_ci": bool(comps["vcfe_mvi_vs_symptom_heuristic"]["reject_null_alpha_0_05"]),
                "vcfe_beats_static_rule_probes_holm_ci": bool(comps["vcfe_mvi_vs_static_rule_probes"]["reject_null_alpha_0_05"]),
                "vcfe_beats_no_active_exp_holm_ci": bool(comps["vcfe_mvi_vs_vcfe_no_active_exp"]["reject_null_alpha_0_05"]),
                "vcfe_beats_no_causal_evidence_holm_ci": bool(comps["vcfe_mvi_vs_vcfe_no_causal_evidence"]["reject_null_alpha_0_05"]),
                "vcfe_beats_no_abstention_holm_ci": bool(comps["vcfe_mvi_vs_vcfe_no_abstention"]["reject_null_alpha_0_05"]),
                "vcfe_beats_no_multicause_recheck_holm_ci": bool(comps["vcfe_mvi_vs_vcfe_no_multicause_recheck"]["reject_null_alpha_0_05"]),
                "vcfe_false_confidence_le_0_15": bool(hm["vcfe_mvi"]["false_confidence_rate"] <= 0.15),
                "peak_rss_le_2048_mib": bool(peak_rss <= 2048.0),
                "all_vcfe_certificates_replayed_verified_match": bool(replay_matches == len(valid_ho) and ledger_check["valid"]),
            },
            "note": (
                "Raw hidden ground-truth case specs are intentionally NOT written to this public artifact "
                "directory to keep independent audit blind; their SHA-256 manifest digest is recorded above."
            ),
        }

    # Cleanup unused dir reference if any
    if (out_dir / "artifact_store_tmp").exists():
        raise RuntimeError("Unexpected store dir")

    summary_path = out_dir / "vcfe_blind_eval_summary.json"
    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    summary_path.write_bytes(summary_bytes)

    # Also write replay manifest + SHA256SUMS.txt
    replay_manifest = {
        "schema_version": "4.0.0",
        "command": "python scripts/aim_ultra/run_vcfe_blind_eval.py",
        "code_commit_sha": commit_sha,
        "preregistration_sha256": prereg_sha,
        "sealed_holdout_manifest_sha256": ho_manifest_sha,
        "master_seed": 20261219,
        "boot_reps": 10000,
    }
    replay_path = out_dir / "replay_manifest.json"
    replay_path.write_text(json.dumps(replay_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compute SHA256SUMS.txt across all generated files in out_dir
    sums_lines: list[str] = []
    for p in sorted(out_dir.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            sums_lines.append(f"{sha256_bytes(p.read_bytes())}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    print(f"WROTE {summary_path}")
    print(f"holdout oracle: {ho_res['n_oracle_valid']}/{ho_res['n_total_generated']} valid (excluded={ho_res['n_oracle_excluded']})")
    print(f"replay: {replay_matches}/{len(valid_ho)} VERIFIED_MATCH | ledger_valid={ledger_check['valid']}")
    print(f"peak_rss_mib={peak_rss:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
