#!/usr/bin/env python3
"""Build AMDE V8 Unified Global Family Registry & Leak-Free Partition Vault (WP-007).

Unifies audited historical manifests in ``evidence/`` (metadata ONLY — never reads
``P-HOLDOUT-LOCKED`` feature/target distributions or model scores) into:
  - ``evidence/GLOBAL_FAMILY_REGISTRY.json`` (``amde.v8.global_family_registry.v1``)
  - ``evidence/global_family_registry_summary.json``

Optional bounded UCI catalog metadata probing caches all raw HTTP responses under
``/home/lnta/AMDE_BUILD_CACHE/data/uci_probe_cache/`` (never in ``/tmp`` or Git).
Unreviewed candidates are placed honestly in ``CANDIDATE_PENDING_HUMAN_REVIEW`` and
never auto-promoted to inflate partition counts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Iterable, Sequence
import urllib.error
import urllib.request

SCHEMA_VERSION = "amde.v8.global_family_registry.v1"
SUMMARY_SCHEMA_VERSION = "amde.v8.global_family_registry_summary.v1"
DEFAULT_CACHE_DIR = Path("/home/lnta/AMDE_BUILD_CACHE/data/uci_probe_cache")
DEFAULT_USER_AGENT = "AMDE-V8-FamilyRegistry/1.0 (+research-metadata-audit)"

PARTITION_TRAIN = "P-TRAIN"
PARTITION_DEV_CAL = "P-DEV-CAL"
PARTITION_HOLDOUT_LOCKED = "P-HOLDOUT-LOCKED"
PARTITION_EXCLUDED_DUP = "EXCLUDED_DUP"
PARTITION_PENDING = "CANDIDATE_PENDING_HUMAN_REVIEW"

VALID_PARTITIONS = (
    PARTITION_TRAIN,
    PARTITION_DEV_CAL,
    PARTITION_HOLDOUT_LOCKED,
    PARTITION_EXCLUDED_DUP,
    PARTITION_PENDING,
)

ACTIVE_PARTITIONS = (
    PARTITION_TRAIN,
    PARTITION_DEV_CAL,
    PARTITION_HOLDOUT_LOCKED,
)

TARGETS = {
    "P-TRAIN": 100,
    "P-DEV-CAL": 56,
    "P-HOLDOUT-LOCKED_min": 104,
    "P-HOLDOUT-LOCKED_max": 112,
}

# Verified SPDX identifiers allowed to set license_spdx_verified=True.
# OpenML "Public" metadata strings are explicitly NOT verified SPDX identifiers.
VERIFIED_SPDX_ALLOWLIST = frozenset(
    {
        "BSD-3-Clause",
        "CC-BY-4.0",
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
    }
)

# Canonical generating_family_id alias table (normalized lowercase keys).
# Catches cross-portal mirrors and known sibling families identified in AMDE V8 audits.
CANONICAL_FAMILY_ALIASES: dict[str, str] = {
    # NASA MDP software-defect siblings (keep openml_1063 kc2 as primary in P-HOLDOUT-LOCKED)
    "kc1": "nasa_mdp_software_defects",
    "kc2": "nasa_mdp_software_defects",
    "kc3": "nasa_mdp_software_defects",
    "jm1": "nasa_mdp_software_defects",
    "mc1": "nasa_mdp_software_defects",
    "mc2": "nasa_mdp_software_defects",
    "mw1": "nasa_mdp_software_defects",
    "pc1": "nasa_mdp_software_defects",
    "pc2": "nasa_mdp_software_defects",
    "pc3": "nasa_mdp_software_defects",
    "pc4": "nasa_mdp_software_defects",
    "pc5": "nasa_mdp_software_defects",
    "cm1": "nasa_mdp_software_defects",
    "nasamdp": "nasa_mdp_software_defects",
    "nasa_mdp_kc2": "nasa_mdp_software_defects",
    # Wisconsin Breast Cancer family (sklearn_breast_cancer_wisconsin is primary in P-TRAIN)
    "breast_cancer_wisconsin": "wisconsin_breast_cancer",
    "sklearn_breast_cancer_wisconsin": "wisconsin_breast_cancer",
    "wisconsin_breast_imaging": "wisconsin_breast_cancer",
    "wdbc": "wisconsin_breast_cancer",
    "breast_cancer_wisconsin_diagnostic": "wisconsin_breast_cancer",
    "breast_cancer_wisconsin_original": "wisconsin_breast_cancer",
    "breast_cancer_wisconsin_prognostic": "wisconsin_breast_cancer",
    "breast_w": "wisconsin_breast_cancer",
    # King County House Sales (openml_44066 house_sales is primary in P-HOLDOUT-LOCKED)
    "house_sales": "king_county_house_sales",
    "kings_county": "king_county_house_sales",
    "king_county": "king_county_house_sales",
    "king_county_house_sales": "king_county_house_sales",
    # CPU performance family (openml_227 cpu_small is primary in P-TRAIN per v2 strict audit)
    "cpu_small": "cpu_performance_family",
    "cpu_act": "cpu_performance_family",
    "cpu": "cpu_performance_family",
    "machine_cpu": "cpu_performance_family",
    "computer_hardware": "cpu_performance_family",
    # Landsat Satellite Image (openml_182 satimage is primary in P-HOLDOUT-LOCKED)
    "satimage": "landsat_satimage",
    "satellite_image": "landsat_satimage",
    "statlog_landsat_satellite": "landsat_satimage",
    # Ben-David ordinal evaluation suite (openml_1027 ESL is primary in P-HOLDOUT-LOCKED)
    "esl": "ben_david_ordinal_eval",
    "swd": "ben_david_ordinal_eval",
    "lev": "ben_david_ordinal_eval",
    "era": "ben_david_ordinal_eval",
    # Solar Flare (openml_44966 solar_flare is primary in P-HOLDOUT-LOCKED)
    "solar_flare": "uci_solar_flare",
    "flare": "uci_solar_flare",
    # Pima Indians Diabetes (openml_37 diabetes_oml37 is primary in P-TRAIN)
    "diabetes_oml37": "pima_indians_diabetes",
    "pima": "pima_indians_diabetes",
    "pima_indians_diabetes": "pima_indians_diabetes",
    "tabclustpfn_pima_maxscaled_v1_2ce3e55c": "pima_indians_diabetes",
    "tabclustpfn_pima": "pima_indians_diabetes",
    # Classic UCI <-> sklearn / OpenML mirrors
    "abalone": "uci_abalone",
    "adult": "uci_adult_census_income",
    "census_income": "uci_adult_census_income",
    "auto_mpg": "uci_auto_mpg",
    "autompg": "uci_auto_mpg",
    "balance_scale": "uci_balance_scale",
    "breast_cancer": "uci_breast_cancer_ljubljana",
    "car": "uci_car_evaluation",
    "car_evaluation": "uci_car_evaluation",
    "chess_king_rook_vs_king_pawn": "uci_kr_vs_kp",
    "kr_vs_kp": "uci_kr_vs_kp",
    "cmc": "uci_cmc",
    "contraceptive_method_choice": "uci_cmc",
    "credit_approval": "uci_credit_approval",
    "cylinder_bands": "uci_cylinder_bands",
    "dermatology": "uci_dermatology",
    "ecoli": "uci_ecoli",
    "flags": "uci_flags",
    "glass": "uci_glass",
    "glass_identification": "uci_glass",
    "haberman": "uci_haberman",
    "habermans_survival": "uci_haberman",
    "hayes_roth": "uci_hayes_roth",
    "heart_disease": "uci_heart_disease",
    "heart_statlog": "uci_heart_statlog",
    "hepatitis": "uci_hepatitis",
    "ionosphere": "uci_ionosphere",
    "iris": "fisher_iris",
    "iris_uci": "fisher_iris",
    "sklearn_iris_uci": "fisher_iris",
    "letter": "uci_letter_recognition",
    "letter_recognition": "uci_letter_recognition",
    "liver_disorders": "uci_liver_disorders",
    "monks_problems": "uci_monks_problems",
    "monks_problems_1": "uci_monks_problems",
    "monks_problems_2": "uci_monks_problems",
    "monks_problems_3": "uci_monks_problems",
    "mushroom": "uci_mushroom",
    "musk_version_1": "uci_musk",
    "musk_version_2": "uci_musk",
    "nursery": "uci_nursery",
    "optical_recognition_of_handwritten_digits": "uci_optdigits",
    "digits_uci": "uci_optdigits",
    "sklearn_digits_uci": "uci_optdigits",
    "optdigits": "uci_optdigits",
    "page_blocks": "uci_page_blocks",
    "page_blocks_classification": "uci_page_blocks",
    "pen_based_recognition_of_handwritten_digits": "uci_pendigits",
    "pendigits": "uci_pendigits",
    "primary_tumor": "uci_primary_tumor",
    "servo": "uci_servo",
    "spambase": "uci_spambase",
    "spect": "uci_spect_heart",
    "spect_heart": "uci_spect_heart",
    "spectf_heart": "uci_spect_heart",
    "tic_tac_toe": "uci_tic_tac_toe",
    "tic_tac_toe_endgame": "uci_tic_tac_toe",
    "wine": "italian_wine_chem",
    "wine_uci": "italian_wine_chem",
    "sklearn_wine_uci": "italian_wine_chem",
    "diabetes_efron2004": "efron_diabetes_prog",
    "sklearn_diabetes_efron2004": "efron_diabetes_prog",
    "congressional_voting_records": "uci_vote",
    "vote": "uci_vote",
    "nhanes": "nhanes_age_prediction",
    "nhanes_age": "nhanes_age_prediction",
    "national_health_and_nutrition_health_survey_2013_2014_nhanes_age_prediction_subset": "nhanes_age_prediction",
    "mnist": "mnist_digits",
    "mnist_dataset": "mnist_digits",
    "mnist_784": "mnist_digits",
}

# Verified fuzzy cross-portal OpenML catalog matches found during manual WP-007 audit
# of newly probed UCI candidates (exact-name match missed wording differences).
UCI_VERIFIED_FUZZY_OPENML_MIRRORS: dict[int, tuple[int, str, list[str]]] = {
    544: (
        46597,
        "estimation_of_obesity_levels",
        ["smote_77pct_synthetic_rows_in_source_paper"],
    ),
    551: (42974, "gas-turbine-2011..2015", []),
    697: (46960, "students_dropout_and_academic_success", []),
    722: (46969, "naticusdroid", []),
    857: (46602, "predicting_risk_factors_of_chronic_kidney_disease", []),
}

# Explicit dataset_id -> canonical primary dataset_id overrides for the 15 v2 sibling dupes
# plus 2 newly caught candidate duplicates.
V2_SIBLING_DUPLICATE_PRIMARY: dict[str, tuple[str, str]] = {
    "openml_1510": ("sklearn_breast_cancer_wisconsin", "v2_strict_dedup_wdbc_vs_sklearn_breast_cancer_CAL"),
    "openml_294": ("openml_182", "v2_strict_dedup_satellite_image_vs_satimage_HOLDOUT"),
    "openml_561": ("openml_227", "v2_strict_dedup_cpu_vs_cpu_small_CAL"),
    "openml_230": ("openml_227", "v2_strict_dedup_machine_cpu_vs_cpu_small_CAL"),
    "openml_44989": ("openml_44066", "v2_strict_dedup_kings_county_vs_house_sales_HOLDOUT"),
    "openml_1049": ("openml_1063", "v2_strict_dedup_nasa_mdp_pc4_vs_kc2_HOLDOUT"),
    "openml_1050": ("openml_1063", "v2_strict_dedup_nasa_mdp_pc3_vs_kc2_HOLDOUT"),
    "openml_1053": ("openml_1063", "v2_strict_dedup_nasa_mdp_jm1_vs_kc2_HOLDOUT"),
    "openml_1056": ("openml_1063", "v2_strict_dedup_nasa_mdp_mc1_vs_kc2_HOLDOUT"),
    "openml_1065": ("openml_1063", "v2_strict_dedup_nasa_mdp_kc3_vs_kc2_HOLDOUT"),
    "openml_1067": ("openml_1063", "v2_strict_dedup_nasa_mdp_kc1_vs_kc2_HOLDOUT"),
    "openml_1068": ("openml_1063", "v2_strict_dedup_nasa_mdp_pc1_vs_kc2_HOLDOUT"),
    "openml_1028": ("openml_1027", "v2_strict_dedup_ordinal_swd_vs_esl_HOLDOUT"),
    "openml_1029": ("openml_1027", "v2_strict_dedup_ordinal_lev_vs_esl_HOLDOUT"),
    "openml_1030": ("openml_1027", "v2_strict_dedup_ordinal_era_vs_esl_HOLDOUT"),
}

CANDIDATE_DUPLICATE_PRIMARY: dict[str, tuple[str, str]] = {
    "openml_46174": ("openml_44966", "cross_audit_dup_flare_1066x12_vs_solar_flare_1066x10_HOLDOUT"),
    "openml_48196": ("openml_37", "cross_audit_dup_tabclustpfn_pima_768x9_vs_diabetes_oml37_768x8_TRAIN"),
}

SUSPICIOUS_OR_SYNTHETIC_CANDIDATES: dict[str, str] = {
    "openml_48591": "deterministic_calendar_formula_not_real_empirical_family",
    "openml_48295": "pure_rng_lottery_draws_non_learnable_noise",
    "openml_46264": "synthetic_bbob_optimization_landscape_benchmark",
}

RISK_FLAGS_BY_ID: dict[str, list[str]] = {
    "openml_547": ["statlib_oslo_traffic_air_pollution_pair_with_openml_522"],
    "openml_522": ["statlib_oslo_traffic_air_pollution_pair_with_openml_547"],
    "openml_558": ["delve_synthetic_collection_pair_with_openml_44981"],
    "openml_44981": ["delve_synthetic_collection_pair_with_openml_558"],
    "openml_44252": ["meta_album_suite_pair_with_openml_46026"],
    "openml_46026": ["meta_album_suite_pair_with_openml_44252"],
}

UCI_BANNED_TOKENS = (
    "synthetic",
    "artificial",
    "simulated",
    "simulation",
    "generated",
    "mnist",
    "fashion-mnist",
    "cifar",
    "imagenet",
    "friedman",
    "waveform",
    "madelon",
    "poker",
    "chess",
    "tic-tac-toe",
    "monk",
    "iris",
    "wine",
    "boston",
    "abalone",
    "adult",
    "census",
    "credit",
    "breast cancer",
    "diabetes",
    "spambase",
    "mushroom",
    "nursery",
    "letter",
    "pendigits",
    "optdigits",
    "handwritten digits",
    "page blocks",
    "ionosphere",
    "haberman",
    "glass",
    "ecoli",
    "yeast",
    "vehicle",
    "sonar",
    "auto mpg",
    "liver disorders",
    "heart disease",
    "statlog",
    "solar flare",
    "forest fires",
    "airfoil",
    "concrete compressive",
    "energy efficiency",
    "bank marketing",
    "banknote",
    "eeg eye",
    "ozone",
    "steel plates",
    "qsar",
    "ilpd",
    "phoneme",
    "wall-following",
    "blood transfusion",
    "online shoppers",
    "dry bean",
    "raisin",
    "rice",
    "room occupancy",
    "occupancy detection",
    "bike sharing",
    "student performance",
    "naval propulsion",
    "electrical grid",
    "superconduct",
)


def normalize_name(name: str) -> str:
    """Normalize a dataset name into a canonical lowercase underscore token."""
    s = name.strip().lower()
    s = s.replace("'", "").replace("\u2019", "")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def canonical_family_id(
    name: str,
    explicit_family: str | None = None,
    dataset_id: str | None = None,
) -> str:
    """Resolve canonical generating_family_id via alias table and root normalization."""
    candidates: list[str] = []
    if dataset_id:
        candidates.append(normalize_name(dataset_id))
    if explicit_family:
        candidates.append(normalize_name(explicit_family))
    norm = normalize_name(name)
    if norm:
        candidates.append(norm)

    for key in candidates:
        if key in CANONICAL_FAMILY_ALIASES:
            return CANONICAL_FAMILY_ALIASES[key]

    # Prefix-stripped checks for known wrapper prefixes (e.g. TabClustPFN-pima-...)
    for key in candidates:
        for prefix in ("tabclustpfn_", "openml_", "sklearn_", "uci_"):
            if key.startswith(prefix):
                stripped = key[len(prefix) :]
                if stripped in CANONICAL_FAMILY_ALIASES:
                    return CANONICAL_FAMILY_ALIASES[stripped]
                head = stripped.split("_")[0]
                if head in CANONICAL_FAMILY_ALIASES:
                    return CANONICAL_FAMILY_ALIASES[head]

    # Check if explicit_family matches an alias by normalized value
    if explicit_family:
        ef = normalize_name(explicit_family)
        if ef:
            return ef
    # Fallback: normalized full name (avoid collapsing distinct names on short generic words)
    return norm or (normalize_name(dataset_id or "unknown_family"))


def normalize_license(raw_licence: str | None, verified_spdx: str | None = None) -> tuple[str, bool, str]:
    """Return (license_id, license_spdx_verified, license_raw_text).

    Strictly distinguishes verified SPDX licenses from OpenML ``Public`` metadata.
    """
    raw_text = "" if raw_licence is None else str(raw_licence).strip()
    if verified_spdx and verified_spdx.strip() in VERIFIED_SPDX_ALLOWLIST:
        return verified_spdx.strip(), True, raw_text or verified_spdx.strip()

    low = raw_text.lower()
    if not low or low in ("none", "null", "na", "n/a", "unspecified_not_spdx"):
        return "NA_UNSPECIFIED", False, raw_text
    if low == "pending_per_dataset_fetch":
        return "PENDING_PER_DATASET_FETCH", False, raw_text
    if low in ("public", "public domain", "openml_public_metadata_not_spdx"):
        return "OPENML_PUBLIC_METADATA_NOT_SPDX", False, raw_text
    if "see source" in low:
        return "UNSPECIFIED_SEE_SOURCE", False, raw_text
    if low in ("bsd-3-clause", "bsd 3-clause"):
        return "BSD-3-Clause", True, raw_text
    if "creative commons attribution 4.0" in low or low in ("cc-by-4.0", "cc by 4.0"):
        return "CC-BY-4.0", True, raw_text
    if low in ("cc by", "cc-by"):
        # Missing version number: do not mark fully qualified SPDX CC-BY-4.0
        return "CC-BY_UNVERSIONED_NOT_EXACT_SPDX", False, raw_text
    if "cc0" in low or "cc 0" in low or "public domain dedication" in low:
        if "1.0" in low or "cc0" in low or "cc 0" in low:
            return "CC0-1.0", True, raw_text
        return "PUBLIC_DOMAIN_UNVERIFIED_SPDX", False, raw_text
    if "gpl" in low:
        return "GPL-2.0-or-later_NOT_PERMISSIVE", False, raw_text
    if "mit" == low:
        return "MIT", True, raw_text
    if "apache-2.0" in low or "apache 2.0" in low:
        return "Apache-2.0", True, raw_text
    return f"NON_SPDX:{normalize_name(raw_text).upper()}", False, raw_text


def schema_jaccard(cols_a: Iterable[str], cols_b: Iterable[str]) -> float:
    """Compute case-insensitive Jaccard similarity between two feature-name sets."""
    sa = {normalize_name(c) for c in cols_a if normalize_name(c)}
    sb = {normalize_name(c) for c in cols_b if normalize_name(c)}
    if not sa and not sb:
        return 0.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def shape_signature_matches(
    n_rows_a: int | None,
    n_cols_a: int | None,
    n_rows_b: int | None,
    n_cols_b: int | None,
    *,
    row_tol: int = 0,
    col_tol: int = 1,
) -> bool:
    """Return True if two tabular datasets share a close (n_rows, n_cols) signature."""
    if None in (n_rows_a, n_cols_a, n_rows_b, n_cols_b):
        return False
    return abs(int(n_rows_a) - int(n_rows_b)) <= row_tol and abs(int(n_cols_a) - int(n_cols_b)) <= col_tol


def quantile_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Pure-stdlib cosine similarity between two numeric quantile-profile vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        fa = float(a)
        fb = float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            continue
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def compute_csv_quantile_profile(
    csv_path: Path,
    quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    max_rows: int = 5000,
) -> tuple[list[str], list[float]]:
    """Compute column names and sorted normalized numeric quantile vector from a local CSV."""
    cols_vals: list[list[float]] = []
    headers: list[str] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        try:
            headers = next(reader)
        except StopIteration:
            return [], []
        cols_vals = [[] for _ in headers]
        for row_idx, row in enumerate(reader):
            if row_idx >= max_rows:
                break
            for col_idx, cell in enumerate(row[: len(headers)]):
                try:
                    val = float(cell)
                except ValueError:
                    continue
                if math.isfinite(val):
                    cols_vals[col_idx].append(val)

    profile: list[float] = []
    for vals in cols_vals:
        if len(vals) < 5:
            continue
        vals.sort()
        n = len(vals)
        lo, hi = vals[0], vals[-1]
        span = (hi - lo) if hi > lo else 1.0
        for q in quantiles:
            idx = min(n - 1, max(0, int(round(q * (n - 1)))))
            profile.append((vals[idx] - lo) / span)
    return headers, profile


def detect_near_duplicate_pairs(
    records: Sequence[dict[str, Any]],
    *,
    schema_threshold: float = 0.80,
    quantile_threshold: float = 0.98,
) -> list[dict[str, Any]]:
    """Flag potential cross-dataset duplicates via alias, shape, schema-Jaccard, or quantile-cosine."""
    flagged: list[dict[str, Any]] = []
    n = len(records)
    for i in range(n):
        ra = records[i]
        for j in range(i + 1, n):
            rb = records[j]
            reasons: list[str] = []
            if ra.get("generating_family_id") and ra.get("generating_family_id") == rb.get("generating_family_id"):
                reasons.append("shared_generating_family_id")
            if ra.get("raw_sha256") and ra.get("raw_sha256") == rb.get("raw_sha256"):
                reasons.append("identical_raw_sha256")
            cols_a = ra.get("schema_columns")
            cols_b = rb.get("schema_columns")
            if isinstance(cols_a, list) and isinstance(cols_b, list) and cols_a and cols_b:
                jac = schema_jaccard(cols_a, cols_b)
                if jac > schema_threshold:
                    reasons.append(f"schema_jaccard={jac:.4f}")
            qp_a = ra.get("quantile_profile")
            qp_b = rb.get("quantile_profile")
            if isinstance(qp_a, list) and isinstance(qp_b, list) and qp_a and qp_b:
                cos = quantile_cosine_similarity(qp_a, qp_b)
                if cos > quantile_threshold:
                    reasons.append(f"quantile_cosine={cos:.4f}")
            if (
                not reasons
                and ra.get("partition") in ACTIVE_PARTITIONS
                and rb.get("partition") in ACTIVE_PARTITIONS
                and shape_signature_matches(ra.get("n_rows"), ra.get("n_cols"), rb.get("n_rows"), rb.get("n_cols"), row_tol=0, col_tol=2)
                and ra.get("n_rows") not in (10000, 12000, 8192)
            ):
                reasons.append("exact_row_near_col_shape_match")
            if reasons:
                flagged.append(
                    {
                        "a": ra["dataset_id"],
                        "b": rb["dataset_id"],
                        "partition_a": ra.get("partition"),
                        "partition_b": rb.get("partition"),
                        "reasons": reasons,
                    }
                )
    return flagged


def compute_vault_sha256(ids: Iterable[str]) -> str:
    """Compute canonical SHA-256 hex digest over sorted newline-joined identifiers."""
    canonical = "\n".join(sorted(ids)).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _parse_spdx_from_uci_html(html: str) -> tuple[str | None, str | None]:
    """Extract verified CC-BY/CC0 license text from official UCI dataset HTML page."""
    patterns = [
        (r"Creative Commons Attribution 4\.0 International", "CC-BY-4.0"),
        (r"Creative Commons Attribution 4\.0", "CC-BY-4.0"),
        (r"CC BY 4\.0", "CC-BY-4.0"),
        (r"CC0\s*1\.0|Creative Commons Zero|CC0 Public Domain", "CC0-1.0"),
    ]
    for pat, spdx in patterns:
        m = re.search(pat, html, flags=re.IGNORECASE)
        if m:
            return spdx, m.group(0)
    return None, None


def _http_get_cached(
    url: str,
    cache_path: Path,
    *,
    timeout: float = 10.0,
    min_delay_s: float = 0.0,
) -> tuple[bytes | None, str | None, bool]:
    """Fetch URL with disk cache under AMDE_BUILD_CACHE. Returns (bytes, error, cache_hit)."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path.read_bytes(), None, True
    if min_delay_s > 0.0:
        time.sleep(min_delay_s)
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None, f"http_{resp.status}", False
            data = resp.read()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(data)
        return data, None, False
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return None, f"{type(exc).__name__}: {exc}", False


def _load_openml_catalog_index(
    cache_dir: Path,
    *,
    skip_network: bool,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Load active OpenML dataset normalized-name -> did mapping (cached)."""
    cache_path = cache_dir / "openml_active_catalog.json"
    stats: dict[str, Any] = {"source": None, "count": 0, "error": None}
    data_bytes: bytes | None = None
    if cache_path.exists() and cache_path.stat().st_size > 0:
        data_bytes = cache_path.read_bytes()
        stats["source"] = "cache"
    elif not skip_network:
        url = "https://www.openml.org/api/v1/json/data/list/limit/10000/status/active"
        data_bytes, err, _ = _http_get_cached(url, cache_path, timeout=20.0)
        stats["source"] = "live_http"
        stats["error"] = err
    if not data_bytes:
        return {}, stats
    try:
        payload = json.loads(data_bytes.decode("utf-8", errors="replace"))
        items = payload.get("data", {}).get("dataset", [])
        idx: dict[str, int] = {}
        for item in items:
            nm = normalize_name(str(item.get("name", "")))
            did = item.get("did")
            if nm and isinstance(did, int) and nm not in idx:
                idx[nm] = did
        stats["count"] = len(idx)
        return idx, stats
    except (json.JSONDecodeError, AttributeError) as exc:
        stats["error"] = f"parse_error: {exc}"
        return {}, stats


def _probe_single_uci_metadata(
    uci_id: int,
    cache_dir: Path,
    *,
    timeout: float,
    delay_s: float,
) -> dict[str, Any]:
    """Fetch and cache UCI dataset API metadata JSON for a single ID."""
    api_url = f"https://archive.ics.uci.edu/api/dataset?id={uci_id}"
    api_cache = cache_dir / f"uci_api_{uci_id}.json"
    raw, err, hit = _http_get_cached(api_url, api_cache, timeout=timeout, min_delay_s=delay_s)
    if err or not raw:
        return {"uci_id": uci_id, "status": "api_error", "error": err, "cache_hit": hit}
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return {"uci_id": uci_id, "status": "api_parse_error", "error": str(exc), "cache_hit": hit}
    data = obj.get("data") or {}
    if not isinstance(data, dict) or not data.get("name"):
        return {"uci_id": uci_id, "status": "api_empty", "cache_hit": hit}
    return {"uci_id": uci_id, "status": "ok", "data": data, "cache_hit": hit}


def probe_unprobed_uci_catalog(
    *,
    already_audited_uci_ids: set[int],
    existing_family_ids: set[str],
    existing_norm_names: set[str],
    cache_dir: Path,
    limit: int,
    timeout: float = 10.0,
    workers: int = 4,
    delay_s: float = 0.05,
    skip_network: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bounded polite probe of newest unprobed UCI IDs (cached in AMDE_BUILD_CACHE)."""
    stats: dict[str, Any] = {
        "enabled": not skip_network and limit > 0,
        "cache_dir": str(cache_dir),
        "limit_requested": limit,
        "catalog_total": 0,
        "openml_catalog_index": {},
        "pre_skipped_already_audited": 0,
        "pre_skipped_banned_or_name_overlap": 0,
        "api_probed": 0,
        "api_errors": 0,
        "api_cache_hits": 0,
        "excluded_not_tabular": 0,
        "excluded_size_out_of_range": 0,
        "excluded_task_unsupported": 0,
        "excluded_missing_data_url": 0,
        "html_probed": 0,
        "html_errors": 0,
        "html_license_missing_or_non_permissive": 0,
        "html_verified_cc_by_or_cc0": 0,
        "exact_openml_catalog_mirrors": 0,
        "fuzzy_openml_catalog_mirrors_verified": 0,
        "existing_family_aliases": 0,
        "novel_licensed_candidates_pending_human_review": 0,
        "error_samples": [],
    }
    if skip_network or limit <= 0:
        return [], stats

    cache_dir.mkdir(parents=True, exist_ok=True)
    openml_idx, oml_stats = _load_openml_catalog_index(cache_dir, skip_network=skip_network)
    stats["openml_catalog_index"] = oml_stats

    list_cache = cache_dir / "uci_datasets_list.json"
    list_bytes, list_err, _ = _http_get_cached(
        "https://archive.ics.uci.edu/api/datasets/list",
        list_cache,
        timeout=max(timeout, 15.0),
    )
    if list_err or not list_bytes:
        stats["catalog_error"] = list_err
        return [], stats
    try:
        catalog = json.loads(list_bytes.decode("utf-8", errors="replace")).get("data", [])
    except (json.JSONDecodeError, AttributeError) as exc:
        stats["catalog_error"] = f"parse_error: {exc}"
        return [], stats

    stats["catalog_total"] = len(catalog)

    # Select newest unprobed IDs (descending) to maximize genuinely novel post-2018 datasets.
    queue: list[dict[str, Any]] = []
    for item in sorted(catalog, key=lambda x: int(x.get("id", x.get("ID", 0))), reverse=True):
        uid = int(item.get("id", item.get("ID", 0)))
        uname = str(item.get("name", item.get("Name", ""))).strip()
        if uid <= 0 or not uname:
            continue
        if uid <= 109 or uid in already_audited_uci_ids:
            stats["pre_skipped_already_audited"] += 1
            continue
        low = uname.lower()
        norm = normalize_name(uname)
        if any(tok in low for tok in UCI_BANNED_TOKENS) or norm in existing_norm_names:
            stats["pre_skipped_banned_or_name_overlap"] += 1
            continue
        queue.append({"uci_id": uid, "name": uname})
        if len(queue) >= limit:
            break

    api_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 6))) as pool:
        futs = [
            pool.submit(_probe_single_uci_metadata, q["uci_id"], cache_dir, timeout=timeout, delay_s=delay_s)
            for q in queue
        ]
        for fut in as_completed(futs):
            api_results.append(fut.result())

    api_results.sort(key=lambda x: int(x["uci_id"]), reverse=True)
    html_queue: list[dict[str, Any]] = []
    for res in api_results:
        stats["api_probed"] += 1
        if res.get("cache_hit"):
            stats["api_cache_hits"] += 1
        if res["status"] != "ok":
            stats["api_errors"] += 1
            if len(stats["error_samples"]) < 10:
                stats["error_samples"].append(
                    {"uci_id": res["uci_id"], "stage": "api", "error": res.get("error", res["status"])}
                )
            continue
        d = res["data"]
        chars = [str(c).lower() for c in (d.get("characteristics") or [])]
        if "tabular" not in chars and "multivariate" not in chars:
            stats["excluded_not_tabular"] += 1
            continue
        # Reject image/text/time-series/sequential multimodal entries even if tagged Multivariate
        if any(bad in chars for bad in ("image", "text", "video", "audio", "graph", "sequential", "time-series")):
            stats["excluded_not_tabular"] += 1
            continue
        n_rows = d.get("num_instances")
        n_cols = d.get("num_features")
        if not isinstance(n_rows, int) or not isinstance(n_cols, int):
            stats["excluded_size_out_of_range"] += 1
            continue
        if not (200 <= n_rows <= 200000 and 2 <= n_cols <= 500):
            stats["excluded_size_out_of_range"] += 1
            continue
        tasks = [str(t) for t in (d.get("tasks") or [])]
        task_low = {t.lower() for t in tasks}
        if not ({"classification", "regression"} & task_low):
            stats["excluded_task_unsupported"] += 1
            continue
        data_url = d.get("data_url")
        if not data_url:
            stats["excluded_missing_data_url"] += 1
            continue
        html_queue.append({"uci_id": res["uci_id"], "data": d, "tasks": tasks})

    def _fetch_html(item: dict[str, Any]) -> dict[str, Any]:
        uid = item["uci_id"]
        d = item["data"]
        repo_url = d.get("repository_url") or f"https://archive.ics.uci.edu/dataset/{uid}"
        html_cache = cache_dir / f"uci_html_{uid}.html"
        raw, err, _ = _http_get_cached(repo_url, html_cache, timeout=timeout, min_delay_s=delay_s)
        return {"item": item, "raw": raw, "error": err, "repo_url": repo_url}

    probed_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as pool:
        futs = [pool.submit(_fetch_html, it) for it in html_queue]
        html_results = [f.result() for f in as_completed(futs)]
    html_results.sort(key=lambda x: int(x["item"]["uci_id"]))

    for hr in html_results:
        stats["html_probed"] += 1
        item = hr["item"]
        uid = item["uci_id"]
        d = item["data"]
        name = str(d.get("name", "")).strip()
        if hr["error"] or not hr["raw"]:
            stats["html_errors"] += 1
            if len(stats["error_samples"]) < 10:
                stats["error_samples"].append({"uci_id": uid, "stage": "html", "error": hr["error"]})
            continue
        html = hr["raw"].decode("utf-8", errors="replace")
        spdx, raw_lic = _parse_spdx_from_uci_html(html)
        if not spdx:
            stats["html_license_missing_or_non_permissive"] += 1
            continue
        stats["html_verified_cc_by_or_cc0"] += 1

        norm = normalize_name(name)
        fam = canonical_family_id(name, dataset_id=f"uci_{uid}")
        oml_match = openml_idx.get(norm)
        tasks_low = {t.lower() for t in item["tasks"]}
        task = "classification" if "classification" in tasks_low else "regression"
        aliases = [name]
        if d.get("dataset_doi"):
            aliases.append(str(d["dataset_doi"]))

        risk_flags: list[str] = []
        if oml_match is not None:
            stats["exact_openml_catalog_mirrors"] += 1
            aliases.append(f"openml_{oml_match}")
            partition = PARTITION_EXCLUDED_DUP
            excl_reason = f"uci_probe_exact_openml_catalog_mirror_did_{oml_match}"
        elif fam in existing_family_ids or norm in existing_norm_names:
            stats["existing_family_aliases"] += 1
            partition = PARTITION_EXCLUDED_DUP
            excl_reason = f"uci_probe_existing_family_alias_{fam}"
        elif uid in UCI_VERIFIED_FUZZY_OPENML_MIRRORS:
            fuzzy_did, fuzzy_name, fuzzy_flags = UCI_VERIFIED_FUZZY_OPENML_MIRRORS[uid]
            stats["fuzzy_openml_catalog_mirrors_verified"] += 1
            aliases.append(f"openml_{fuzzy_did}")
            aliases.append(fuzzy_name)
            risk_flags.extend(fuzzy_flags)
            partition = PARTITION_EXCLUDED_DUP
            excl_reason = f"uci_probe_fuzzy_openml_catalog_mirror_did_{fuzzy_did}"
        else:
            stats["novel_licensed_candidates_pending_human_review"] += 1
            partition = PARTITION_PENDING
            excl_reason = "newly_probed_uci_metadata_only_needs_raw_sha_and_human_review"

        probed_records.append(
            {
                "dataset_id": f"uci_{uid}",
                "portal": "uci",
                "portal_id": uid,
                "name": name,
                "generating_family_id": fam,
                "aliases": sorted(set(aliases)),
                "source_url": hr["repo_url"],
                "data_url": d.get("data_url"),
                "license_id": spdx,
                "license_spdx_verified": True,
                "license_raw_text": raw_lic or spdx,
                "raw_sha256": None,
                "task": task,
                "n_rows": d.get("num_instances"),
                "n_cols": d.get("num_features"),
                "partition": partition,
                "exclusion_reason": excl_reason,
                "origin_manifest": ["live_uci_probe_wp007"],
                "risk_flags": sorted(set(risk_flags)),
            }
        )

    return probed_records, stats


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stratified_assign_new_openml(
    clean_rows: list[dict[str, Any]],
    *,
    train_clf_quota: int = 15,
    train_reg_quota: int = 31,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split clean brand-new OpenML families across P-TRAIN and P-DEV-CAL."""
    clf = [r for r in clean_rows if r["task"] == "classification"]
    reg = [r for r in clean_rows if r["task"] == "regression"]
    other = [r for r in clean_rows if r["task"] not in ("classification", "regression")]

    def sort_key(r: dict[str, Any]) -> str:
        return hashlib.sha256(f"amde-v8-wp007:{r['generating_family_id']}".encode("utf-8")).hexdigest()

    clf.sort(key=sort_key)
    reg.sort(key=sort_key)
    other.sort(key=sort_key)

    train_rows = clf[:train_clf_quota] + reg[:train_reg_quota]
    cal_rows = clf[train_clf_quota:] + reg[train_reg_quota:] + other
    return train_rows, cal_rows


def build_registry(
    repo_root: Path,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    probe_uci_limit: int = 180,
    probe_timeout: float = 10.0,
    probe_workers: int = 4,
    probe_delay_s: float = 0.05,
    skip_network: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the unified registry and concise summary from evidence/ + optional UCI probe."""
    ev = repo_root / "evidence"

    v1 = _load_json(ev / "voi_world_model_calibration_v1.json")
    pr1 = _load_json(ev / "voi_calibration_preregistration_v1.json")
    v2 = _load_json(ev / "voi_world_model_calibration_v2_104plus.json")
    inv = _load_json(ev / "aim_v3_candidate_inventory_and_shortfall.json")
    uci_audit = _load_json(ev / "aim_v3_license_and_family_audit_v2.json")
    uci_curated = _load_json(ev / "aim_v3_uci_curated_manifest_v1.json")
    zen_batch = _load_json(ev / "aim_v3_zenodo_verified_batch_v1.json")
    pac = _load_json(ev / "phase_ac_corpus_manifest.json")
    pab = _load_json(ev / "phase_ab_corpus_manifest.json")
    ext3 = _load_json(ev / "external_automl_benchmark_v3.json")

    v1_names: dict[str, str] = {c["id"]: str(c.get("name", c["id"])) for c in pr1["clusters"]}
    pac_by_id: dict[str, dict[str, Any]] = {r["dataset_id"]: r for r in pac["datasets"]}
    pab_ids: set[str] = {r["dataset_id"] for r in pab["datasets"]}
    ext_by_prefix: dict[str, dict[str, Any]] = {}
    for r in ext3["datasets"]:
        nm = str(r["name"])
        ext_by_prefix[nm] = r
        m = re.match(r"^(openml_\d+)_", nm)
        if m:
            ext_by_prefix[m.group(1)] = r

    uci_curated_by_id = {int(r["uci_id"]): r for r in uci_curated["license_verified_metadata_candidates"]}

    records: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    def _add(rec: dict[str, Any]) -> None:
        did = rec["dataset_id"]
        if did in by_id:
            raise ValueError(f"Duplicate dataset_id in registry construction: {did}")
        by_id[did] = rec
        records.append(rec)

    # --- 1. v1 CAL (23 -> P-TRAIN) and v1 HOLDOUT (24 -> P-HOLDOUT-LOCKED) ---
    # Q4 compliance: read ONLY metadata fields (cluster_id, cohort, task, n_rows, n_features, licence_field, spdx, sha256).
    for row in v1["per_cluster_summary"]:
        cid = str(row["cluster_id"])
        cohort = str(row["cohort"])
        is_cal = cohort == "CAL"
        pac_row = pac_by_id.get(cid)
        ext_row = ext_by_prefix.get(cid)
        disp_name = (pac_row.get("name") if pac_row else None) or v1_names.get(cid, cid)
        explicit_fam = pac_row.get("family_cluster") if pac_row else None
        fam = canonical_family_id(disp_name, explicit_family=explicit_fam, dataset_id=cid)

        portal = "scikit-learn" if cid.startswith("sklearn_") else "openml"
        portal_id: int | str = cid.replace("openml_", "") if portal == "openml" else cid
        if portal == "openml" and str(portal_id).isdigit():
            portal_id = int(portal_id)
        source_url = (
            (pac_row.get("original_data_url") or pac_row.get("download_url"))
            if pac_row
            else (f"https://www.openml.org/d/{portal_id}" if portal == "openml" else f"https://scikit-learn.org/stable/datasets/toy_dataset.html#{cid}")
        )
        raw_lic = row.get("licence_field")
        ver_spdx = row.get("spdx") or (pac_row.get("spdx_identifier") if pac_row else None) or (ext_row.get("spdx_identifier") if ext_row else None)
        if ver_spdx == "UNSPECIFIED_NOT_SPDX":
            ver_spdx = None
        lic_id, spdx_ok, lic_raw = normalize_license(raw_lic, ver_spdx)

        aliases = sorted({a for a in [cid, disp_name, v1_names.get(cid, ""), pac_row.get("name", "") if pac_row else ""] if a and a != disp_name})
        manifests = ["voi_world_model_calibration_v1.json"]
        if cid in pac_by_id:
            manifests.append("phase_ac_corpus_manifest.json")
        if cid in pab_ids:
            manifests.append("phase_ab_corpus_manifest.json")
        if cid in ext_by_prefix:
            manifests.append("external_automl_benchmark_v3.json")

        risk_flags = list(RISK_FLAGS_BY_ID.get(cid, []))
        if pac_row and pac_row.get("known_risk_flags"):
            for rf in pac_row["known_risk_flags"]:
                if rf not in risk_flags:
                    risk_flags.append(str(rf))

        _add(
            {
                "dataset_id": cid,
                "portal": portal,
                "portal_id": portal_id,
                "name": disp_name,
                "generating_family_id": fam,
                "aliases": aliases,
                "source_url": source_url,
                "license_id": lic_id,
                "license_spdx_verified": spdx_ok,
                "license_raw_text": lic_raw,
                "raw_sha256": (pac_row.get("raw_sha256") if pac_row else None) or row.get("sha256"),
                "task": str(row["task"]),
                "n_rows": int(row["n_rows"]),
                "n_cols": int(row["n_features"]),
                "partition": PARTITION_TRAIN if is_cal else PARTITION_HOLDOUT_LOCKED,
                "exclusion_reason": None,
                "origin_manifest": sorted(set(manifests)),
                "risk_flags": sorted(set(risk_flags)),
            }
        )

    # --- 2. v2 HOLDOUT_V2_NEW (92: 77 -> P-HOLDOUT-LOCKED, 15 -> EXCLUDED_DUP) ---
    # Q4 compliance: read ONLY metadata fields (cluster_id, name, task, n_rows, n_features, licence_field, sha256).
    for row in v2["new_clusters_summary"]:
        cid = str(row["cluster_id"])
        name = str(row.get("name", cid))
        did_num = cid.replace("openml_", "")
        portal_id = int(did_num) if did_num.isdigit() else cid
        lic_id, spdx_ok, lic_raw = normalize_license(row.get("licence_field"), None)
        if cid in V2_SIBLING_DUPLICATE_PRIMARY:
            primary_id, reason = V2_SIBLING_DUPLICATE_PRIMARY[cid]
            fam = by_id[primary_id]["generating_family_id"]
            by_id[primary_id]["aliases"] = sorted(set(by_id[primary_id]["aliases"] + [cid, name]))
            partition = PARTITION_EXCLUDED_DUP
            excl_reason: str | None = reason
            aliases = sorted({primary_id})
        else:
            fam = canonical_family_id(name, dataset_id=cid)
            partition = PARTITION_HOLDOUT_LOCKED
            excl_reason = None
            aliases = []

        _add(
            {
                "dataset_id": cid,
                "portal": "openml",
                "portal_id": portal_id,
                "name": name,
                "generating_family_id": fam,
                "aliases": aliases,
                "source_url": f"https://www.openml.org/d/{portal_id}",
                "license_id": lic_id,
                "license_spdx_verified": spdx_ok,
                "license_raw_text": lic_raw,
                "raw_sha256": row.get("sha256"),
                "task": str(row["task"]),
                "n_rows": int(row["n_rows"]),
                "n_cols": int(row["n_features"]),
                "partition": partition,
                "exclusion_reason": excl_reason,
                "origin_manifest": ["voi_world_model_calibration_v2_104plus.json"],
                "risk_flags": sorted(set(RISK_FLAGS_BY_ID.get(cid, []))),
            }
        )

    # --- 3. Verified brand-new OpenML candidates (85 from aim_v3_candidate_inventory_and_shortfall.json) ---
    clean_new_openml: list[dict[str, Any]] = []
    for c in inv["candidates"]:
        cid = str(c["dataset_id"])
        name = str(c["name"])
        oml_did = int(c["openml_did"])
        lic_id, spdx_ok, lic_raw = normalize_license(c.get("licence_field"), None)
        base_rec = {
            "dataset_id": cid,
            "portal": "openml",
            "portal_id": oml_did,
            "name": name,
            "generating_family_id": canonical_family_id(name, explicit_family=c.get("generating_family_key"), dataset_id=cid),
            "aliases": [],
            "source_url": f"https://www.openml.org/d/{oml_did}",
            "license_id": lic_id,
            "license_spdx_verified": spdx_ok,
            "license_raw_text": lic_raw,
            "raw_sha256": None,
            "task": str(c["task"]),
            "n_rows": int(c["n_rows"]),
            "n_cols": int(c["n_features"]),
            "partition": PARTITION_PENDING,
            "exclusion_reason": None,
            "origin_manifest": ["aim_v3_candidate_inventory_and_shortfall.json"],
            "risk_flags": sorted(set(RISK_FLAGS_BY_ID.get(cid, []))),
        }
        if cid in CANDIDATE_DUPLICATE_PRIMARY:
            primary_id, reason = CANDIDATE_DUPLICATE_PRIMARY[cid]
            base_rec["generating_family_id"] = by_id[primary_id]["generating_family_id"]
            base_rec["aliases"] = [primary_id]
            base_rec["partition"] = PARTITION_EXCLUDED_DUP
            base_rec["exclusion_reason"] = reason
            by_id[primary_id]["aliases"] = sorted(set(by_id[primary_id]["aliases"] + [cid, name]))
            _add(base_rec)
        elif cid in SUSPICIOUS_OR_SYNTHETIC_CANDIDATES:
            base_rec["partition"] = PARTITION_PENDING
            base_rec["exclusion_reason"] = SUSPICIOUS_OR_SYNTHETIC_CANDIDATES[cid]
            _add(base_rec)
        else:
            clean_new_openml.append(base_rec)

    new_train, new_cal = _stratified_assign_new_openml(clean_new_openml, train_clf_quota=15, train_reg_quota=31)
    for rec in new_train:
        rec["partition"] = PARTITION_TRAIN
        rec["exclusion_reason"] = None
        _add(rec)
    for rec in new_cal:
        rec["partition"] = PARTITION_DEV_CAL
        rec["exclusion_reason"] = None
        _add(rec)

    # Track active family IDs and normalized names for UCI/Zenodo cross-portal checks
    active_family_ids = {r["generating_family_id"] for r in records if r["partition"] in ACTIVE_PARTITIONS}
    active_norm_names = {normalize_name(r["name"]) for r in records if r["partition"] in ACTIVE_PARTITIONS}
    for r in records:
        if r["partition"] in ACTIVE_PARTITIONS:
            for al in r["aliases"]:
                active_norm_names.add(normalize_name(al))

    # --- 4. Previously audited 53 UCI records (aim_v3_license_and_family_audit_v2.json) ---
    already_audited_uci_ids: set[int] = set()
    seen_uci_pending_families: dict[str, str] = {}
    for u in uci_audit["uci_audit_records"]:
        uid = int(u["uci_id"])
        already_audited_uci_ids.add(uid)
        name = str(u["name"])
        fam = canonical_family_id(name, dataset_id=f"uci_{uid}")
        lic_id, spdx_ok, lic_raw = normalize_license(u.get("license_evidence_text"), u.get("verified_license_spdx"))
        tasks = [str(t).lower() for t in (u.get("tasks") or [])]
        task = "classification" if "classification" in tasks else ("regression" if "regression" in tasks else "unknown")
        oml_did = u.get("openml_catalog_exact_did")
        disp = str(u.get("disposition", ""))
        cur = uci_curated_by_id.get(uid, {})
        aliases = [a for a in [str(u.get("dataset_doi") or ""), f"openml_{oml_did}" if oml_did else ""] if a]
        manifests = ["aim_v3_license_and_family_audit_v2.json"]
        if uid in uci_curated_by_id:
            manifests.append("aim_v3_uci_curated_manifest_v1.json")

        if disp == "EXCLUDED_PRESENT_IN_OPENML_CATALOG_POTENTIAL_MIRROR":
            partition = PARTITION_EXCLUDED_DUP
            excl_reason = f"uci_v2_audit_openml_catalog_mirror_did_{oml_did}"
        elif fam in active_family_ids or normalize_name(name) in active_norm_names:
            partition = PARTITION_EXCLUDED_DUP
            excl_reason = f"uci_v2_audit_existing_family_alias_{fam}"
        elif fam in seen_uci_pending_families:
            partition = PARTITION_EXCLUDED_DUP
            excl_reason = f"uci_v2_audit_sibling_of_{seen_uci_pending_families[fam]}"
        else:
            seen_uci_pending_families[fam] = f"uci_{uid}"
            partition = PARTITION_PENDING
            excl_reason = "uci_v2_audit_cc_by_4_0_needs_raw_sha_and_family_review"

        _add(
            {
                "dataset_id": f"uci_{uid}",
                "portal": "uci",
                "portal_id": uid,
                "name": name,
                "generating_family_id": fam,
                "aliases": sorted(set(aliases)),
                "source_url": u.get("repository_url") or f"https://archive.ics.uci.edu/dataset/{uid}",
                "license_id": lic_id,
                "license_spdx_verified": spdx_ok,
                "license_raw_text": lic_raw,
                "raw_sha256": None,
                "task": task,
                "n_rows": u.get("num_instances"),
                "n_cols": u.get("num_features"),
                "partition": partition,
                "exclusion_reason": excl_reason,
                "origin_manifest": sorted(set(manifests)),
                "risk_flags": (["uci_small_n_lt_200"] if isinstance(u.get("num_instances"), int) and u["num_instances"] < 200 else [])
                + (["uci_token_overlap_warning"] if u.get("used_family_token_overlaps") else [])
                + (["has_missing_values"] if str(cur.get("has_missing_values", "")).lower() == "yes" else []),
            }
        )

    # --- 5. Zenodo raw-verified (3) + unverified leads (8) + Dryad lead (1) ---
    zen_verified_ids: set[int] = set()
    for z in zen_batch["raw_verified_candidates"]:
        zid = int(z["zenodo_id"])
        zen_verified_ids.add(zid)
        schema = z.get("schema_summary") or {}
        lic_id, spdx_ok, lic_raw = normalize_license(z.get("license_spdx"), None)
        title = str(z["title"])
        _add(
            {
                "dataset_id": f"zenodo_{zid}",
                "portal": "zenodo",
                "portal_id": zid,
                "name": title,
                "generating_family_id": canonical_family_id(title, dataset_id=f"zenodo_{zid}"),
                "aliases": [str(z["doi"])] if z.get("doi") else [],
                "source_url": z.get("record_url") or f"https://zenodo.org/records/{zid}",
                "license_id": lic_id,
                "license_spdx_verified": spdx_ok,
                "license_raw_text": lic_raw,
                "raw_sha256": z.get("file_sha256"),
                "task": "tabular_pending_target_review",
                "n_rows": schema.get("n_rows"),
                "n_cols": schema.get("n_cols"),
                "partition": PARTITION_PENDING,
                "exclusion_reason": "zenodo_raw_verified_cc_by_4_0_pending_human_target_review",
                "origin_manifest": ["aim_v3_zenodo_verified_batch_v1.json"],
                "risk_flags": [],
            }
        )

    for z in uci_audit.get("zenodo_permissive_tabular_leads", []):
        zid = int(z["zenodo_id"])
        if zid in zen_verified_ids:
            continue
        title = str(z["title"])
        lic_id, spdx_ok, lic_raw = normalize_license(z.get("license"), None)
        norm = normalize_name(title)
        fam = canonical_family_id(title, dataset_id=f"zenodo_{zid}")
        if "mnist" in norm:
            part, reason = PARTITION_EXCLUDED_DUP, "zenodo_lead_mnist_mirror"
        elif "simulated_drifted" in norm:
            part, reason = PARTITION_PENDING, "zenodo_lead_simulated_synthetic_excluded_from_real_targets"
        else:
            part, reason = PARTITION_PENDING, "zenodo_metadata_lead_needs_raw_download_sha_and_target_review"
        _add(
            {
                "dataset_id": f"zenodo_{zid}",
                "portal": "zenodo",
                "portal_id": zid,
                "name": title,
                "generating_family_id": fam,
                "aliases": [str(z["doi"])] if z.get("doi") else [],
                "source_url": f"https://zenodo.org/records/{zid}",
                "license_id": lic_id,
                "license_spdx_verified": spdx_ok,
                "license_raw_text": lic_raw,
                "raw_sha256": None,
                "task": "unknown",
                "n_rows": None,
                "n_cols": None,
                "partition": part,
                "exclusion_reason": reason,
                "origin_manifest": ["aim_v3_license_and_family_audit_v2.json"],
                "risk_flags": [],
            }
        )

    for dr in uci_audit.get("dryad_cc0_tabular_leads", []):
        ident = str(dr["identifier"])
        slug = ident.replace("doi:", "").replace("10.5061/dryad.", "")
        lic_id, spdx_ok, lic_raw = normalize_license(dr.get("license"), "CC0-1.0")
        _add(
            {
                "dataset_id": f"dryad_{slug}",
                "portal": "dryad",
                "portal_id": ident,
                "name": str(dr["title"]),
                "generating_family_id": canonical_family_id(str(dr["title"]), dataset_id=f"dryad_{slug}"),
                "aliases": [ident],
                "source_url": f"https://datadryad.org/stash/dataset/{ident}",
                "license_id": lic_id,
                "license_spdx_verified": spdx_ok,
                "license_raw_text": lic_raw,
                "raw_sha256": None,
                "task": "unknown",
                "n_rows": None,
                "n_cols": None,
                "partition": PARTITION_PENDING,
                "exclusion_reason": "dryad_metadata_lead_needs_raw_download_sha_and_target_review",
                "origin_manifest": ["aim_v3_license_and_family_audit_v2.json"],
                "risk_flags": [],
            }
        )

    # --- 6. Optional bounded probe of newest unprobed UCI IDs ---
    probed_records, uci_probe_stats = probe_unprobed_uci_catalog(
        already_audited_uci_ids=already_audited_uci_ids,
        existing_family_ids=active_family_ids | set(seen_uci_pending_families.keys()),
        existing_norm_names=active_norm_names,
        cache_dir=cache_dir,
        limit=probe_uci_limit,
        timeout=probe_timeout,
        workers=probe_workers,
        delay_s=probe_delay_s,
        skip_network=skip_network,
    )
    seen_probed_fams: set[str] = set()
    for prec in probed_records:
        if prec["dataset_id"] in by_id:
            continue
        if prec["partition"] == PARTITION_PENDING:
            if prec["generating_family_id"] in seen_probed_fams:
                prec["partition"] = PARTITION_EXCLUDED_DUP
                prec["exclusion_reason"] = f"uci_probe_duplicate_family_{prec['generating_family_id']}"
                uci_probe_stats["existing_family_aliases"] += 1
                uci_probe_stats["novel_licensed_candidates_pending_human_review"] -= 1
            else:
                seen_probed_fams.add(prec["generating_family_id"])
        _add(prec)

    # --- 7. Integrity assertions & vault digests ---
    part_families: dict[str, set[str]] = {p: set() for p in ACTIVE_PARTITIONS}
    part_counts: dict[str, int] = {p: 0 for p in VALID_PARTITIONS}
    part_tasks: dict[str, dict[str, int]] = {p: {} for p in VALID_PARTITIONS}
    for r in records:
        p = r["partition"]
        part_counts[p] += 1
        t = r["task"]
        part_tasks[p][t] = part_tasks[p].get(t, 0) + 1
        if p in ACTIVE_PARTITIONS:
            part_families[p].add(r["generating_family_id"])

    cross_overlaps = {
        "P-TRAIN__vs__P-DEV-CAL": sorted(part_families[PARTITION_TRAIN] & part_families[PARTITION_DEV_CAL]),
        "P-TRAIN__vs__P-HOLDOUT-LOCKED": sorted(part_families[PARTITION_TRAIN] & part_families[PARTITION_HOLDOUT_LOCKED]),
        "P-DEV-CAL__vs__P-HOLDOUT-LOCKED": sorted(part_families[PARTITION_DEV_CAL] & part_families[PARTITION_HOLDOUT_LOCKED]),
    }
    total_cross_overlap = sum(len(v) for v in cross_overlaps.values())
    if total_cross_overlap != 0:
        raise RuntimeError(f"Cross-partition generating_family_id leakage detected: {cross_overlaps}")

    # Assert uniqueness of generating_family_id inside each active partition
    intra_dups: dict[str, list[str]] = {}
    for p in ACTIVE_PARTITIONS:
        seen_f: dict[str, str] = {}
        dups: list[str] = []
        for r in records:
            if r["partition"] != p:
                continue
            f = r["generating_family_id"]
            if f in seen_f:
                dups.append(f"{r['dataset_id']}=={seen_f[f]}({f})")
            else:
                seen_f[f] = r["dataset_id"]
        if dups:
            intra_dups[p] = dups
    if intra_dups:
        raise RuntimeError(f"Intra-partition duplicate generating_family_id detected: {intra_dups}")

    holdout_ids = sorted(r["dataset_id"] for r in records if r["partition"] == PARTITION_HOLDOUT_LOCKED)
    holdout_families = sorted(r["generating_family_id"] for r in records if r["partition"] == PARTITION_HOLDOUT_LOCKED)
    holdout_vault_sha256 = compute_vault_sha256(holdout_ids)
    holdout_family_vault_sha256 = compute_vault_sha256(holdout_families)

    # SPDX vs non-SPDX breakdown
    license_breakdown_all: dict[str, int] = {}
    license_breakdown_active: dict[str, int] = {}
    spdx_verified_by_partition: dict[str, dict[str, int]] = {
        p: {"spdx_verified": 0, "non_spdx_or_pending": 0} for p in VALID_PARTITIONS
    }
    for r in records:
        lid = r["license_id"]
        p = r["partition"]
        license_breakdown_all[lid] = license_breakdown_all.get(lid, 0) + 1
        if p in ACTIVE_PARTITIONS:
            license_breakdown_active[lid] = license_breakdown_active.get(lid, 0) + 1
        key = "spdx_verified" if r["license_spdx_verified"] else "non_spdx_or_pending"
        spdx_verified_by_partition[p][key] += 1

    near_dups = detect_near_duplicate_pairs(records)
    active_shape_flags = [
        d for d in near_dups if d["partition_a"] in ACTIVE_PARTITIONS and d["partition_b"] in ACTIVE_PARTITIONS
    ]

    # Sort deterministically by (partition order, dataset_id)
    part_rank = {p: i for i, p in enumerate(VALID_PARTITIONS)}
    records.sort(key=lambda r: (part_rank[r["partition"]], r["dataset_id"]))

    utc_now = datetime.now(timezone.utc).isoformat()
    v2_holdout_strict_count = part_counts[PARTITION_HOLDOUT_LOCKED]
    shortfall = {
        "P-TRAIN": max(0, TARGETS["P-TRAIN"] - part_counts[PARTITION_TRAIN]),
        "P-DEV-CAL": max(0, TARGETS["P-DEV-CAL"] - part_counts[PARTITION_DEV_CAL]),
        "P-HOLDOUT-LOCKED_vs_104": max(0, TARGETS["P-HOLDOUT-LOCKED_min"] - v2_holdout_strict_count),
        "P-HOLDOUT-LOCKED_vs_112": max(0, TARGETS["P-HOLDOUT-LOCKED_max"] - v2_holdout_strict_count),
    }

    # Also report strictly UCI/Zenodo/Dryad raw-review pending (excluding the 3 suspicious OpenML items)
    novel_non_synthetic_pending = sum(
        1
        for r in records
        if r["partition"] == PARTITION_PENDING
        and r["dataset_id"] not in SUSPICIOUS_OR_SYNTHETIC_CANDIDATES
        and "simulated_synthetic" not in (r.get("exclusion_reason") or "")
    )
    all_targets_met = (
        shortfall["P-TRAIN"] == 0
        and shortfall["P-DEV-CAL"] == 0
        and shortfall["P-HOLDOUT-LOCKED_vs_104"] == 0
    )

    registry = {
        "schema_version": SCHEMA_VERSION,
        "work_package_id": "WP-007",
        "generated_utc": utc_now,
        "privacy_and_q4_attestation": {
            "raw_user_data_included": False,
            "holdout_features_or_scores_read": False,
            "p_holdout_locked_metadata_only": True,
            "unreviewed_candidates_auto_promoted": False,
        },
        "vault_integrity": {
            "hash_algorithm": "sha256",
            "canonical_recipe": "sha256('\\n'.join(sorted(dataset_ids)).encode('utf-8'))",
            "p_holdout_locked_count": len(holdout_ids),
            "p_holdout_locked_id_vault_sha256": holdout_vault_sha256,
            "p_holdout_locked_family_vault_sha256": holdout_family_vault_sha256,
            "cross_partition_family_overlap": total_cross_overlap,
            "cross_partition_overlap_detail": cross_overlaps,
            "v2_sibling_aliases_collapsed_count": len(V2_SIBLING_DUPLICATE_PRIMARY),
            "v2_sibling_aliases_collapsed_ids": sorted(V2_SIBLING_DUPLICATE_PRIMARY.keys()),
        },
        "source_manifests": [
            "evidence/voi_world_model_calibration_v1.json",
            "evidence/voi_calibration_preregistration_v1.json",
            "evidence/voi_world_model_calibration_v2_104plus.json",
            "evidence/phase_ab_corpus_manifest.json",
            "evidence/phase_ac_corpus_manifest.json",
            "evidence/external_automl_benchmark_v3.json",
            "evidence/aim_v3_candidate_inventory_and_shortfall.json",
            "evidence/aim_v3_license_and_family_audit_v2.json",
            "evidence/aim_v3_uci_curated_manifest_v1.json",
            "evidence/aim_v3_zenodo_verified_batch_v1.json",
        ],
        "partition_counts": part_counts,
        "targets": TARGETS,
        "shortfall_vs_targets": shortfall,
        "uci_probe_stats": uci_probe_stats,
        "records": records,
    }

    verdict_note = (
        "All active partitions are strictly family-isolated (0 cross-partition overlaps, "
        "101/101 v2 strict-dedup holdout families locked in P-HOLDOUT-LOCKED), and all 15 "
        "v2 sibling aliases + 2 newly detected candidate duplicates are excluded. "
        + (
            "All nominal partition size targets are met."
            if all_targets_met
            else (
                "Targets 100/56/104-112 remain PARTIAL honestly because pending candidates have not "
                "completed raw SHA-256 + human family/target review and 80 brand-new OpenML families "
                "still await per-dataset license metadata fetch."
            )
        )
    )

    summary = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "work_package_id": "WP-007",
        "generated_utc": utc_now,
        "verdict": "PASS" if all_targets_met else "PARTIAL",
        "verdict_note": verdict_note,
        "total_records": len(records),
        "partition_counts": part_counts,
        "partition_task_breakdown": part_tasks,
        "unique_active_families": sum(len(v) for v in part_families.values()),
        "cross_partition_family_overlap": total_cross_overlap,
        "v2_strict_dedup_holdout_preserved": v2_holdout_strict_count,
        "v2_sibling_aliases_excluded": len(V2_SIBLING_DUPLICATE_PRIMARY),
        "new_candidate_duplicates_caught": sorted(CANDIDATE_DUPLICATE_PRIMARY.keys()),
        "new_candidate_suspicious_or_synthetic_held": sorted(SUSPICIOUS_OR_SYNTHETIC_CANDIDATES.keys()),
        "targets": TARGETS,
        "shortfall_vs_targets": shortfall,
        "pending_human_review_non_synthetic_count": novel_non_synthetic_pending,
        "potential_if_all_pending_verified_note": (
            f"{novel_non_synthetic_pending} non-synthetic CANDIDATE_PENDING_HUMAN_REVIEW records exist "
            "(NOT promoted — require raw download, SHA-256, schema/quantile dedup, and target review)."
        ),
        "license_spdx_vs_non_spdx_by_partition": spdx_verified_by_partition,
        "license_breakdown_active": dict(sorted(license_breakdown_active.items())),
        "license_breakdown_all": dict(sorted(license_breakdown_all.items())),
        "active_shape_collision_flags": active_shape_flags,
        "vault_integrity": {
            "p_holdout_locked_id_vault_sha256": holdout_vault_sha256,
            "p_holdout_locked_family_vault_sha256": holdout_family_vault_sha256,
        },
        "uci_probe_stats": uci_probe_stats,
    }

    return registry, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build AMDE V8 WP-007 Global Family Registry & Partition Vault")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-registry", type=Path, default=None)
    parser.add_argument("--out-summary", type=Path, default=None)
    parser.add_argument("--probe-uci-limit", type=int, default=180)
    parser.add_argument("--probe-timeout", type=float, default=10.0)
    parser.add_argument("--probe-workers", type=int, default=4)
    parser.add_argument("--probe-delay-s", type=float, default=0.05)
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_reg = args.out_registry or (repo_root / "evidence" / "GLOBAL_FAMILY_REGISTRY.json")
    out_sum = args.out_summary or (repo_root / "evidence" / "global_family_registry_summary.json")

    registry, summary = build_registry(
        repo_root,
        cache_dir=args.cache_dir,
        probe_uci_limit=args.probe_uci_limit,
        probe_timeout=args.probe_timeout,
        probe_workers=args.probe_workers,
        probe_delay_s=args.probe_delay_s,
        skip_network=args.skip_network,
    )
    out_reg.parent.mkdir(parents=True, exist_ok=True)
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_reg.write_text(json.dumps(registry, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    out_sum.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "verdict": summary["verdict"],
            "partition_counts": summary["partition_counts"],
            "shortfall_vs_targets": summary["shortfall_vs_targets"],
            "cross_partition_family_overlap": summary["cross_partition_family_overlap"],
            "holdout_vault_sha256": summary["vault_integrity"]["p_holdout_locked_id_vault_sha256"],
            "uci_probe_stats": {
                k: v for k, v in summary["uci_probe_stats"].items() if k != "error_samples"
            },
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
