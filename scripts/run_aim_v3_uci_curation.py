"""Strict AIM V3 UCI metadata & license curation pipeline (zero fake families, zero holdout peeking).

Scans UCI's live catalog API, checks individual dataset metadata (`license`, `data_type`,
`num_instances`, `num_features`, `tasks`), cross-checks against all existing V1+V2+V3
OpenML inventories, and records exact inclusion/exclusion rationale + shortfall vs 56!
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import urllib.request

PERMISSIVE_LICENSE_TOKENS = ("cc by", "cc-by", "cc0", "creative commons attribution", "public domain", "mit", "bsd")
BANNED_NAME_TOKENS = ("synthetic", "artificial", "simulated", "friedman", "waveform", "led", "hyperplane", "agrawal", "toy", "mnist", "cifar", "fashion", "image", "audio", "speech", "text", "tweet", "sms", "news", "imdb")


def _norm(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


def _fetch_json(url: str, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "amde-aim-v3-curator/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    # Build exclusion set from V1+V2+V3 OpenML inventories (name normalization + root tokens).
    used_names: set[str] = set()
    for p in (
        "evidence/voi_world_model_calibration_v1.json",
        "evidence/voi_world_model_calibration_v2_104plus.json",
        "evidence/aim_v3_candidate_inventory_and_shortfall.json",
    ):
        fp = Path(p)
        if not fp.exists():
            continue
        doc = json.loads(fp.read_text(encoding="utf-8"))
        for c in doc.get("candidates", []):
            used_names.add(_norm(str(c.get("name", ""))))
        for row in doc.get("clusters", []):
            used_names.add(_norm(str(row.get("name", row.get("dataset_name", "")))))
        for row in doc.get("holdout_results", []):
            used_names.add(_norm(str(row.get("dataset_name", row.get("name", "")))))

    cat = _fetch_json("https://archive.ics.uci.edu/api/datasets/list", timeout=15.0)
    items = cat.get("data", [])
    eligible_pre = []
    excluded_pre = {"name_overlap": 0, "banned_token": 0}
    for it in items:
        name = str(it.get("name", ""))
        nn = _norm(name)
        if nn in used_names:
            excluded_pre["name_overlap"] += 1
            continue
        if any(tok in name.lower() for tok in BANNED_NAME_TOKENS):
            excluded_pre["banned_token"] += 1
            continue
        eligible_pre.append((int(it["id"]), name))

    # Respectful bounded individual metadata inspection (first 100 eligible candidates).
    verified_candidates = []
    excluded_meta = {"not_tabular": 0, "size_out_of_range": 0, "task_unsupported": 0, "fetch_error": 0, "missing_data_url": 0}
    license_breakdown = {"api_permissive_verified": 0, "api_license_missing_needs_page_check": 0, "api_non_permissive": 0}
    probe_limit = 100
    for uci_id, name in eligible_pre[:probe_limit]:
        try:
            detail = _fetch_json(f"https://archive.ics.uci.edu/api/dataset?id={uci_id}", timeout=8.0)
            d = detail.get("data", {})
            chars = [str(c) for c in (d.get("characteristics") or [])]
            if not any(t in c.lower() for c in chars for t in ("tabular", "multivariate")):
                excluded_meta["not_tabular"] += 1
                continue
            n_inst = d.get("num_instances")
            n_feat = d.get("num_features")
            if n_inst is None or int(n_inst) < 100 or int(n_inst) > 50000:
                excluded_meta["size_out_of_range"] += 1
                continue
            if n_feat is None or int(n_feat) < 3 or int(n_feat) > 300:
                excluded_meta["size_out_of_range"] += 1
                continue
            tasks = [str(t) for t in (d.get("tasks") or [])]
            if not any(t.lower() in ("classification", "regression") for t in tasks):
                excluded_meta["task_unsupported"] += 1
                continue
            data_url = d.get("data_url")
            if not data_url:
                excluded_meta["missing_data_url"] += 1
                continue
            add_info = d.get("additional_info") if isinstance(d.get("additional_info"), dict) else {}
            lic = str(d.get("license") or add_info.get("license") or "").strip()
            if not lic:
                lic_status = "API_LICENSE_OMITTED_HTML_VERIFICATION_REQUIRED"
                license_breakdown["api_license_missing_needs_page_check"] += 1
            elif any(tok in lic.lower() for tok in PERMISSIVE_LICENSE_TOKENS):
                lic_status = "API_PERMISSIVE_VERIFIED"
                license_breakdown["api_permissive_verified"] += 1
            else:
                lic_status = "API_NON_PERMISSIVE_OR_UNKNOWN"
                license_breakdown["api_non_permissive"] += 1
            verified_candidates.append(
                {
                    "uci_id": uci_id,
                    "name": name,
                    "repository_url": d.get("repository_url"),
                    "data_url": data_url,
                    "dataset_doi": d.get("dataset_doi"),
                    "license_metadata": lic or None,
                    "license_status": lic_status,
                    "subject_area": d.get("area"),
                    "characteristics": chars,
                    "tasks": tasks,
                    "num_instances": int(n_inst),
                    "num_features": int(n_feat),
                    "has_missing_values": d.get("has_missing_values"),
                    "download_status": "METADATA_ONLY_SHA_AND_CROSS_PORTAL_DEDUP_PENDING",
                }
            )
        except Exception:
            excluded_meta["fetch_error"] += 1
        time.sleep(0.03)

    out = {
        "schema": "amde-v8-aim-v3-uci-curated-manifest/1.0.0",
        "catalog_total": len(items),
        "pre_excluded": excluded_pre,
        "metadata_probed_count": min(probe_limit, len(eligible_pre)),
        "remaining_unprobed_count": max(0, len(eligible_pre) - probe_limit),
        "metadata_excluded": excluded_meta,
        "license_breakdown": license_breakdown,
        "tabular_candidate_metadata_count": len(verified_candidates),
        "license_verified_metadata_candidates": verified_candidates,
        "license_verified_metadata_count": license_breakdown["api_permissive_verified"],
        "frozen_v3_shortfall_before_download_verification": 56,
        "shortfall_closed_now": False,
        "honesty_note": "UCI /api/dataset?id=<id> exposes tabular/task/size/DOI/data_url but omits the license field in JSON. Zero datasets are promoted toward closing the 56-family shortfall until HTML/DOI license terms (CC BY 4.0 / CC0 / Public Domain), raw SHA-256, and cross-portal OpenML V1+V2+V3 deduplication are independently verified.",
    }
    Path("evidence/aim_v3_uci_curated_manifest_v1.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("catalog_total", "pre_excluded", "metadata_probed_count", "remaining_unprobed_count", "metadata_excluded", "license_breakdown", "tabular_candidate_metadata_count", "license_verified_metadata_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
