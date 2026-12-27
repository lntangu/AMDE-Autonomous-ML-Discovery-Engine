"""Tests for WP-007 Unified Global Family Registry & Leak-Free Partition Vault."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts" / "anmc_train") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "anmc_train"))

import build_global_family_registry as reg_mod  # noqa: E402

REGISTRY_PATH = REPO_ROOT / "evidence" / "GLOBAL_FAMILY_REGISTRY.json"
SUMMARY_PATH = REPO_ROOT / "evidence" / "global_family_registry_summary.json"
V1_PATH = REPO_ROOT / "evidence" / "voi_world_model_calibration_v1.json"
V2_PATH = REPO_ROOT / "evidence" / "voi_world_model_calibration_v2_104plus.json"

EXPECTED_V2_SIBLING_DUPS = frozenset(
    {
        "openml_1510",
        "openml_294",
        "openml_561",
        "openml_230",
        "openml_44989",
        "openml_1049",
        "openml_1050",
        "openml_1053",
        "openml_1056",
        "openml_1065",
        "openml_1067",
        "openml_1068",
        "openml_1028",
        "openml_1029",
        "openml_1030",
    }
)


def _load_registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def test_registry_schema_and_privacy_flags() -> None:
    reg = _load_registry()
    assert reg["schema_version"] == "amde.v8.global_family_registry.v1"
    assert reg["privacy_and_q4_attestation"]["raw_user_data_included"] is False
    assert reg["privacy_and_q4_attestation"]["holdout_features_or_scores_read"] is False
    assert reg["privacy_and_q4_attestation"]["unreviewed_candidates_auto_promoted"] is False

    seen_ids: set[str] = set()
    required_keys = {
        "dataset_id",
        "portal",
        "portal_id",
        "generating_family_id",
        "aliases",
        "source_url",
        "license_id",
        "license_spdx_verified",
        "raw_sha256",
        "task",
        "n_rows",
        "n_cols",
        "partition",
        "exclusion_reason",
    }
    for row in reg["records"]:
        assert required_keys.issubset(row.keys())
        assert row["partition"] in reg_mod.VALID_PARTITIONS
        assert row["dataset_id"] not in seen_ids
        seen_ids.add(row["dataset_id"])
        # OpenML "Public" metadata must never be mislabeled as verified SPDX.
        if row["license_id"] == "OPENML_PUBLIC_METADATA_NOT_SPDX":
            assert row["license_spdx_verified"] is False


def test_zero_cross_partition_family_overlap() -> None:
    reg = _load_registry()
    families_by_part: dict[str, set[str]] = {p: set() for p in reg_mod.ACTIVE_PARTITIONS}
    for row in reg["records"]:
        p = row["partition"]
        if p in families_by_part:
            fid = row["generating_family_id"]
            assert fid not in families_by_part[p], f"Duplicate family {fid} inside {p}"
            families_by_part[p].add(fid)

    assert not (families_by_part["P-TRAIN"] & families_by_part["P-DEV-CAL"])
    assert not (families_by_part["P-TRAIN"] & families_by_part["P-HOLDOUT-LOCKED"])
    assert not (families_by_part["P-DEV-CAL"] & families_by_part["P-HOLDOUT-LOCKED"])
    assert reg["vault_integrity"]["cross_partition_family_overlap"] == 0


def test_all_15_v2_sibling_aliases_collapsed_or_excluded() -> None:
    reg = _load_registry()
    by_id = {r["dataset_id"]: r for r in reg["records"]}
    assert len(EXPECTED_V2_SIBLING_DUPS) == 15

    for dup_id in EXPECTED_V2_SIBLING_DUPS:
        assert dup_id in by_id, f"Missing v2 sibling alias row: {dup_id}"
        rec = by_id[dup_id]
        assert rec["partition"] == "EXCLUDED_DUP", f"{dup_id} leaked into {rec['partition']}"
        primary_id, _ = reg_mod.V2_SIBLING_DUPLICATE_PRIMARY[dup_id]
        assert primary_id in by_id
        assert rec["generating_family_id"] == by_id[primary_id]["generating_family_id"]


def test_all_101_v2_strict_dedup_holdout_families_preserved_in_locked_vault() -> None:
    reg = _load_registry()
    by_id = {r["dataset_id"]: r for r in reg["records"]}
    v1 = json.loads(V1_PATH.read_text(encoding="utf-8"))
    v2 = json.loads(V2_PATH.read_text(encoding="utf-8"))

    v1_holdout_ids = {r["cluster_id"] for r in v1["per_cluster_summary"] if r["cohort"] != "CAL"}
    v1_cal_ids = {r["cluster_id"] for r in v1["per_cluster_summary"] if r["cohort"] == "CAL"}
    v2_new_ids = {r["cluster_id"] for r in v2["new_clusters_summary"]}
    expected_strict_holdout = v1_holdout_ids | (v2_new_ids - EXPECTED_V2_SIBLING_DUPS)

    assert len(v1_cal_ids) == 23
    assert len(v1_holdout_ids) == 24
    assert len(expected_strict_holdout) == 101

    locked_ids = {r["dataset_id"] for r in reg["records"] if r["partition"] == "P-HOLDOUT-LOCKED"}
    assert locked_ids == expected_strict_holdout

    # Verify all 23 v1 CAL rows stay in P-TRAIN (zero leakage to DEV-CAL or HOLDOUT).
    for cid in v1_cal_ids:
        assert by_id[cid]["partition"] == "P-TRAIN"


def test_newly_caught_candidate_duplicates_excluded() -> None:
    reg = _load_registry()
    by_id = {r["dataset_id"]: r for r in reg["records"]}
    assert by_id["openml_46174"]["partition"] == "EXCLUDED_DUP"
    assert by_id["openml_46174"]["generating_family_id"] == by_id["openml_44966"]["generating_family_id"]
    assert by_id["openml_48196"]["partition"] == "EXCLUDED_DUP"
    assert by_id["openml_48196"]["generating_family_id"] == by_id["openml_37"]["generating_family_id"]
    if "uci_887" in by_id:
        assert by_id["uci_887"]["partition"] == "EXCLUDED_DUP"
        assert by_id["uci_887"]["generating_family_id"] == by_id["openml_46946"]["generating_family_id"]


def test_vault_sha256_matches_recomputed_digest_and_summary() -> None:
    reg = _load_registry()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    locked_ids = sorted(r["dataset_id"] for r in reg["records"] if r["partition"] == "P-HOLDOUT-LOCKED")
    locked_fams = sorted(r["generating_family_id"] for r in reg["records"] if r["partition"] == "P-HOLDOUT-LOCKED")

    recomputed_id_sha = hashlib.sha256("\n".join(locked_ids).encode("utf-8")).hexdigest()
    recomputed_fam_sha = hashlib.sha256("\n".join(locked_fams).encode("utf-8")).hexdigest()

    assert reg["vault_integrity"]["p_holdout_locked_id_vault_sha256"] == recomputed_id_sha
    assert reg["vault_integrity"]["p_holdout_locked_family_vault_sha256"] == recomputed_fam_sha
    assert summary["vault_integrity"]["p_holdout_locked_id_vault_sha256"] == recomputed_id_sha
    assert summary["vault_integrity"]["p_holdout_locked_family_vault_sha256"] == recomputed_fam_sha
    assert summary["partition_counts"] == reg["partition_counts"]
    assert summary["total_records"] == len(reg["records"])


def test_synthetic_dedup_alias_schema_jaccard_and_quantile_cosine() -> None:
    # 1. Alias resolution catches cross-portal siblings
    assert reg_mod.canonical_family_id("wdbc") == reg_mod.canonical_family_id(
        "Breast Cancer Wisconsin (Diagnostic)"
    )
    assert reg_mod.canonical_family_id("kc1") == reg_mod.canonical_family_id("mw1")
    assert reg_mod.canonical_family_id("kings_county") == reg_mod.canonical_family_id("house_sales")
    assert reg_mod.canonical_family_id("cpu_small") == reg_mod.canonical_family_id("machine_cpu")
    assert reg_mod.canonical_family_id("satimage") == reg_mod.canonical_family_id("satellite_image")
    assert reg_mod.canonical_family_id("ESL") == reg_mod.canonical_family_id("SWD")

    # 2. Schema-Jaccard > 0.80 detection
    cols_a = ["age", "bmi", "bp", "chol", "glucose", "target"]
    cols_b = ["age", "bmi", "bp", "chol", "glucose", "outcome"]  # 5/7 = 0.714
    cols_c = ["age", "bmi", "bp", "chol", "glucose", "target_v2"]
    assert reg_mod.schema_jaccard(cols_a, cols_b) < 0.80
    assert reg_mod.schema_jaccard(cols_a, cols_a) == 1.0
    cols_d = ["age", "bmi", "bp", "chol", "glucose", "sex", "target"]  # 6/7 = 0.857
    assert reg_mod.schema_jaccard(cols_a + ["sex"], cols_d) == 1.0
    assert reg_mod.schema_jaccard(cols_a, cols_d) > 0.80

    # 3. Quantile-cosine > 0.98 detection via CSV helper
    with tempfile.TemporaryDirectory() as tmp:
        p1 = Path(tmp) / "a.csv"
        p2 = Path(tmp) / "b.csv"
        rows = ["age,bmi,bp,chol,glucose,target"]
        for i in range(1, 31):
            rows.append(f"{20+i},{18.0+i*0.3:.2f},{100+i},{150+i*2},{80+i*1.5:.2f},{i%2}")
        p1.write_text("\n".join(rows) + "\n", encoding="utf-8")
        # Slightly shifted copy with same normalized quantile geometry + renamed target
        rows2 = ["age,bmi,bp,chol,glucose,label"]
        for i in range(1, 31):
            rows2.append(f"{20.01+i:.2f},{18.0+i*0.3:.2f},{100+i},{150+i*2},{80+i*1.5:.2f},{i%2}")
        p2.write_text("\n".join(rows2) + "\n", encoding="utf-8")

        h1, q1 = reg_mod.compute_csv_quantile_profile(p1)
        h2, q2 = reg_mod.compute_csv_quantile_profile(p2)
        assert reg_mod.schema_jaccard(h1, h2) == 5 / 7
        assert reg_mod.quantile_cosine_similarity(q1, q2) > 0.98

        flagged = reg_mod.detect_near_duplicate_pairs(
            [
                {
                    "dataset_id": "syn_a",
                    "generating_family_id": "fam_alpha",
                    "partition": "P-TRAIN",
                    "n_rows": 30,
                    "n_cols": 6,
                    "schema_columns": cols_a,
                    "quantile_profile": q1,
                },
                {
                    "dataset_id": "syn_b",
                    "generating_family_id": "fam_beta",
                    "partition": "P-HOLDOUT-LOCKED",
                    "n_rows": 30,
                    "n_cols": 6,
                    "schema_columns": cols_d,
                    "quantile_profile": q2,
                },
            ]
        )
        assert len(flagged) == 1
        reason_str = " ".join(flagged[0]["reasons"])
        assert "schema_jaccard=" in reason_str
        assert "quantile_cosine=" in reason_str
        # Verify non-duplicate quantile vector does NOT trigger > 0.98
        assert reg_mod.quantile_cosine_similarity([1, 0, 0, 1, 0], [0, 1, 1, 0, 0]) == 0.0
        assert cols_c != cols_a
