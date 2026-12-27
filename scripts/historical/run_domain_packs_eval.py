"""Reproducible controlled evaluation for Survival & Ranking Domain Packs.

Note: Uses deterministic synthetic right-censored survival (including imbalanced
registry vs shifted trial cohorts) and graded query-group ranking fixtures for
mathematical & domain-contract validation. NOT a clinical or external benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from amde_v8.ranking import HybridRecommender, RankingDiscoveryWorkflow
from amde_v8.survival import SurvivalDiscoveryWorkflow


def _run_survival_regime(name: str, censor_scale: float, *, seeds: tuple[int, ...] = (11, 22, 33)) -> dict:
    per_seed = []
    with tempfile.TemporaryDirectory(prefix="amde_surv_eval_") as td:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            n_reg, n_tri = 160, 60
            X_reg = rng.normal(0.0, 1.0, size=(n_reg, 5))
            # Shifted feature distribution for smaller unseen trial cohort
            X_tri = rng.normal(0.35, 1.15, size=(n_tri, 5))
            X = np.vstack([X_reg, X_tri])
            cohorts = ["registry"] * n_reg + ["trial"] * n_tri
            beta = np.array([1.0, -0.8, 0.5, -0.3, 0.0])
            rate = np.exp(np.clip(X @ beta, -3.0, 3.0))
            ev_t = rng.exponential(1.0 / rate) + 0.05
            ce_t = rng.exponential(censor_scale, size=n_reg + n_tri) + 0.05
            times = np.minimum(ev_t, ce_t)
            events = (ev_t <= ce_t).astype(np.int64)
            rep = SurvivalDiscoveryWorkflow(Path(td) / f"{name}_{seed}").run(
                X, times, events, cohorts=cohorts, run_id=f"{name}-{seed}", n_splits=4, l2=0.3, seed=seed
            )
            per_seed.append(
                {
                    "seed": seed,
                    "censoring_rate": rep.censoring_rate,
                    "selected_model": rep.selected_model,
                    "cv_metrics": rep.cv_metrics,
                    "cohort_metrics": rep.cohort_metrics,
                    "loco_ood_metrics": rep.loco_ood_metrics,
                }
            )
    models = ("kaplan_meier", "cox_ph_l2", "weibull_aft", "cox_aft_blend")
    summary = {}
    for m in models:
        summary[m] = {
            "mean_harrell_c": round(float(np.mean([s["cv_metrics"][m]["harrell_c_index"] for s in per_seed])), 6),
            "mean_uno_c": round(float(np.mean([s["cv_metrics"][m]["mean_fold_uno_c_index"] for s in per_seed])), 6),
            "mean_ipcw_ibs": round(float(np.mean([s["cv_metrics"][m]["mean_fold_ipcw_ibs"] for s in per_seed])), 6),
        }
    return {
        "regime": name,
        "mean_censoring_rate": round(float(np.mean([s["censoring_rate"] for s in per_seed])), 4),
        "summary": summary,
        "mean_loco_trial_harrell_c": round(
            float(np.mean([s["loco_ood_metrics"]["trial"]["harrell_c_index"] for s in per_seed if "trial" in s["loco_ood_metrics"]])), 6
        ),
        "medical_validity_claim": False,
        "per_seed": per_seed,
    }


def _run_ranking_eval(*, seeds: tuple[int, ...] = (11, 22, 33)) -> dict:
    per_seed = []
    with tempfile.TemporaryDirectory(prefix="amde_rank_eval_") as td:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            w_true = np.array([1.2, -0.9, 0.7, 0.25, 0.0])
            rows, rels, qids = [], [], []
            for q in range(32):
                Xq = rng.normal(0.0, 1.0, size=(10, 5))
                sc = Xq @ w_true + rng.normal(0.0, 0.35, size=10)
                rk = np.argsort(np.argsort(sc))
                rel = np.where(rk >= 8, 3.0, np.where(rk >= 5, 1.0, 0.0))
                rows.append(Xq)
                rels.extend(rel.tolist())
                qids.extend([f"q{q}"] * 10)
            rep = RankingDiscoveryWorkflow(Path(td) / f"rk_{seed}").run(
                np.vstack(rows), rels, qids, k=5, n_splits=4, run_id=f"rk-{seed}", seed=seed
            )
            per_seed.append({"seed": seed, "selected_model": rep.selected_model, "cv_metrics": rep.cv_metrics})

    summary = {}
    for m in ("pointwise_ridge", "pairwise_logistic"):
        summary[m] = {
            "mean_ndcg@5": round(float(np.mean([s["cv_metrics"][m]["ndcg@5"] for s in per_seed])), 6),
            "mean_map@5": round(float(np.mean([s["cv_metrics"][m]["map@5"] for s in per_seed])), 6),
            "mean_mrr": round(float(np.mean([s["cv_metrics"][m]["mrr"] for s in per_seed])), 6),
        }

    # Cold-start hybrid recommender check
    inter = [
        ("u1", "i1", 5.0), ("u1", "i2", 4.5), ("u1", "i3", 1.0),
        ("u2", "i1", 4.8), ("u2", "i4", 1.2), ("u3", "i2", 4.2), ("u3", "i3", 1.5), ("u3", "i4", 1.0),
    ]
    feats = {"i1": [1.0, 0.0], "i2": [0.9, 0.1], "i3": [0.0, 1.0], "i4": [0.1, 0.9], "i_cold_pos": [0.95, 0.05], "i_cold_neg": [0.05, 0.95]}
    rec = HybridRecommender(rank=2).fit(inter, item_features=feats)
    pred = rec.predict_pairs([("u1", "i4"), ("u_new", "i_cold_pos"), ("u_new", "i_cold_neg")])
    return {
        "n_queries": 32,
        "docs_per_query": 10,
        "summary": summary,
        "cold_start_probe": {
            "cold_start_count": pred["cold_start_count"],
            "warm_neg_score": round(pred["scores"][0], 4),
            "cold_pos_score": round(pred["scores"][1], 4),
            "cold_neg_score": round(pred["scores"][2], 4),
        },
        "per_seed": per_seed,
    }


def main() -> int:
    payload = {
        "schema": "amde-v8-domain-packs-survival-ranking-eval/1.0.0",
        "evidence_scope": "CONTROLLED_SYNTHETIC_DOMAIN_CONTRACT_VALIDATION_NOT_EXTERNAL_CLINICAL_BENCHMARK",
        "survival": [
            _run_survival_regime("light_censoring", 4.0),
            _run_survival_regime("moderate_censoring", 1.5),
            _run_survival_regime("heavy_censoring", 0.7),
        ],
        "ranking": _run_ranking_eval(),
    }
    out = Path("evidence/domain_packs_survival_ranking_bench_v1.json")
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(out), "survival": {r["regime"]: (r["mean_censoring_rate"], r["summary"], r["mean_loco_trial_harrell_c"]) for r in payload["survival"]}, "ranking": payload["ranking"]["summary"], "cold_start": payload["ranking"]["cold_start_probe"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
