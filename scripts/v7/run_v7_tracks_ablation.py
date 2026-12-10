"""Controlled 5-seed Validation-Only Ablation of the Five Omega Discovery Tracks (7.1-7.5).

STRICT ISOLATION RULE:
  Evaluates strictly on `build_discovery_tasks()` + `build_validation_tasks()`.
  NEVER accesses `SealedOODSuite` or the Phase 6 confirmatory OOD suite.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amde.v6.benchmarks import build_discovery_tasks, build_validation_tasks
from amde.v7.behavioral_fingerprint import audit_fingerprint_fidelity
from amde.v7.discovery import AMDEV7DiscoveryEngine, V7DiscoveryConfig


def _summarize(scores: list[float], elapsed: list[float]) -> dict[str, Any]:
    return {
        "n_seeds": len(scores),
        "val_mean": round(float(statistics.mean(scores)), 6),
        "val_median": round(float(statistics.median(scores)), 6),
        "val_std": round(float(statistics.stdev(scores)) if len(scores) > 1 else 0.0, 6),
        "elapsed_median_s": round(float(statistics.median(elapsed)), 4),
        "per_seed_val": [round(float(s), 6) for s in scores],
    }


def main() -> int:
    tasks = build_discovery_tasks()
    vals = build_validation_tasks()
    seeds = [42, 101, 202, 303, 404]

    configs: list[tuple[str, dict[str, Any]]] = [
        ("V7_Baseline_ff4c195", {}),
        ("Track7.1_VoI", {"use_voi_selection": True}),
        ("Track7.2_SemanticFP", {"use_semantic_fingerprint_index": True}),
        ("Track7.3_Adversarial", {"use_adversarial_coevolution": True}),
        ("Track7.4_Compositional", {"use_compositional_synthesis": True}),
        ("V7_Omega_Combined", V7DiscoveryConfig.omega_default().to_dict()),
    ]

    results: dict[str, Any] = {}
    for label, overrides in configs:
        val_scores: list[float] = []
        elapsed_l: list[float] = []
        tele_samples: list[dict[str, Any]] = []
        for s in seeds:
            kw = dict(overrides)
            kw["eval_budget"] = 40
            kw["seed"] = s
            kw["workers"] = 4
            kw.pop("meta_policy_history_path", None)
            cfg = V7DiscoveryConfig(**{k: v for k, v in kw.items() if k in V7DiscoveryConfig.__dataclass_fields__})
            out = AMDEV7DiscoveryEngine(cfg).discover(tasks, validation_tasks=vals, ood_suite=None)
            val_scores.append(float(out["validation"]["validation_fitness"]))
            elapsed_l.append(float(out["elapsed_s"]))
            if len(tele_samples) == 0:
                tele_samples.append(out["omega_tracks"])
        results[label] = {
            **_summarize(val_scores, elapsed_l),
            "sample_telemetry": tele_samples[0],
        }
        print(
            f"{label:24s}: val_mean={results[label]['val_mean']:.4f} "
            f"val_med={results[label]['val_median']:.4f} "
            f"std={results[label]['val_std']:.4f} "
            f"elapsed={results[label]['elapsed_median_s']:.3f}s"
        )

    # Track 7.5 2-episode transfer ablation in a temporary ledger
    with tempfile.TemporaryDirectory() as td:
        lpath = str(Path(td) / "ablation_meta.jsonl")
        ep1 = AMDEV7DiscoveryEngine(V7DiscoveryConfig.omega_default(eval_budget=40, seed=11, workers=4, meta_policy_history_path=lpath)).discover(
            tasks, validation_tasks=vals, ood_suite=None
        )
        ep2 = AMDEV7DiscoveryEngine(V7DiscoveryConfig.omega_default(eval_budget=40, seed=42, workers=4, meta_policy_history_path=lpath)).discover(
            tasks, validation_tasks=vals, ood_suite=None
        )
        results["Track7.5_MetaTransfer_2Ep"] = {
            "ep1_seed11_val": float(ep1["validation"]["validation_fitness"]),
            "ep2_seed42_val": float(ep2["validation"]["validation_fitness"]),
            "ep2_meta_info": ep2["omega_tracks"]["track_7_5_meta_policy"],
        }

    fp_audit = audit_fingerprint_fidelity(cosine_threshold=0.997, max_desc_diff=0.04)
    report = {
        "schema_version": "amde.v7.tracks_ablation_v1",
        "isolation_note": "Evaluated strictly on discovery + validation suites; zero access to SealedOODSuite or confirmatory OOD.",
        "eval_budget": 40,
        "seeds": seeds,
        "fingerprint_collision_audit": fp_audit,
        "ablations": results,
    }
    out_path = ROOT / "reports" / "v7" / "v7_tracks_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} (FP={fp_audit['false_positive_rate']}, FN={fp_audit['false_negative_rate']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
