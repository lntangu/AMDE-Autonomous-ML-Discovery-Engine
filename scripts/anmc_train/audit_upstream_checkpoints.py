"""WP-005: Reproducible upstream checkpoint metadata, revision & license audit.

Queries Hugging Face Hub API metadata ONLY (never downloads weights unless
an explicit future fetch command is invoked) and records immutable commit SHAs,
file sizes, LFS SHA-256 digests, and license tags into
`evidence/anmc_upstream_provenance_v1.json`.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any
import urllib.request

SPEC_REPOS: list[tuple[str, str, list[str]]] = [
    ("SPEC-D1", "jingang/TabICL", ["tabicl-classifier-v2-20260212.ckpt", "tabicl-regressor-v2-20260212.ckpt"]),
    ("SPEC-D2", "amazon/chronos-bolt-tiny", ["model.safetensors", "config.json"]),
    ("SPEC-D2", "amazon/chronos-bolt-mini", ["model.safetensors", "config.json"]),
    ("SPEC-D3", "facebook/convnext-tiny-224", ["pytorch_model.bin", "config.json", "preprocessor_config.json"]),
    ("SPEC-D3-OPT", "google/siglip2-base-patch16-224", ["model.safetensors", "config.json", "tokenizer.json"]),
    (
        "SPEC-D4",
        "sentence-transformers/all-MiniLM-L6-v2",
        ["model.safetensors", "onnx/model.onnx", "onnx/model_quint8_avx2.onnx", "tokenizer.json", "config.json"],
    ),
    ("SPEC-D5", "ntu-spml/distilhubert", ["model.safetensors", "pytorch_model.bin", "config.json"]),
    ("SPEC-D5", "MIT/ast-finetuned-audioset-10-10-0.4593", ["model.safetensors", "pytorch_model.bin", "config.json"]),
    ("SPEC-D5-OPT", "microsoft/wavlm-base-plus", ["pytorch_model.bin", "config.json"]),
]

DEFAULT_ALLOWED = frozenset({"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0"})


def audit_upstream(*, timeout_s: float = 15.0) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema_version": "amde.v8.anmc_upstream_provenance.v1",
        "work_package_id": "WP-005",
        "queried_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "weights_downloaded": False,
        "cache_target": "/home/lnta/AMDE_BUILD_CACHE/weights",
        "entries": [],
    }
    for spec_id, repo, wanted in SPEC_REPOS:
        url = f"https://huggingface.co/api/models/{repo}?blobs=true"
        rec: dict[str, Any] = {"spec_id": spec_id, "repo_id": repo, "api_url": url}
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "amde-v8-provenance-audit/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            card_lic = ((data.get("cardData") or {}).get("license") or "").strip().lower() or None
            tags_lic = sorted([t for t in (data.get("tags") or []) if t.startswith("license:")])
            rec["status"] = "VERIFIED_METADATA"
            rec["revision_sha"] = data.get("sha")
            rec["gated"] = bool(data.get("gated", False))
            rec["card_license"] = card_lic
            rec["tags_license"] = tags_lic
            rec["license_policy_status"] = (
                "ALLOWED"
                if (card_lic in DEFAULT_ALLOWED)
                else "NEEDS_UPSTREAM_LICENSE_FILE_CHECK"
            )
            rec["last_modified"] = data.get("lastModified")
            rec["library_name"] = data.get("library_name")
            siblings = {s["rfilename"]: s for s in (data.get("siblings") or [])}
            rec["onnx_files_present"] = sorted([k for k in siblings if k.endswith(".onnx")])
            rec["artifacts"] = []
            for fn in wanted:
                if fn in siblings:
                    s = siblings[fn]
                    lfs = s.get("lfs") or {}
                    rec["artifacts"].append(
                        {
                            "filename": fn,
                            "size_bytes": lfs.get("size") or s.get("size"),
                            "lfs_sha256": lfs.get("sha256") or lfs.get("oid"),
                            "blob_id": s.get("blobId"),
                        }
                    )
        except Exception as exc:
            rec["status"] = "FETCH_ERROR"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        out["entries"].append(rec)
    return out


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    dest = repo_root / "evidence" / "anmc_upstream_provenance_v1.json"
    result = audit_upstream()
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ok = sum(1 for e in result["entries"] if e["status"] == "VERIFIED_METADATA")
    print(f"WP-005 provenance audit: {ok}/{len(result['entries'])} verified -> {dest}")
    return 0 if ok == len(result["entries"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
