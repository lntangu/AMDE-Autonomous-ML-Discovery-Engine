"""Reproducible CPU-first Kaggle-style Tabular Classification Example (BSD-3-Clause offline dataset).

Demonstrates:
- Group-aware leakage-free split (PR-003)
- Strict train-only preprocessing (StandardScaler inside pipeline)
- Baseline model evaluation (ROC-AUC, accuracy, Brier) + shadow-mode RegimeAwareOptimizerRouter receipt
- Strict submission CSV generation & validation (`[0, 1]` probability bounds, exact IDs, zero NaN/Inf)
- Runtime and RSS profiling (zero external network, zero hidden labels, zero GPU/LLM)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.resources import ResourceControllerV2
from amde_v8.compat import build_logistic_regression
from amde_v8.geometry import estimate_feature_conditioning
from amde_v8.kaggle_readiness import competition_compliance_checklist, write_validated_submission_csv
from amde_v8.optimizer_router import RegimeAwareOptimizerRouter, WorkloadProfile


def main() -> int:
    t0 = time.perf_counter()
    ds = load_breast_cancer()
    X = np.ascontiguousarray(ds.data, dtype=np.float64)
    y = np.ascontiguousarray(ds.target, dtype=np.int64)
    ds_sha = hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()

    seen: dict[bytes, int] = {}
    groups = []
    for row in X:
        k = row.tobytes()
        if k not in seen:
            seen[k] = len(seen)
        groups.append(seen[k])
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
    assert_zero_duplicate_leakage(X[tr_idx].tolist(), X[te_idx].tolist())

    pipe = make_pipeline(StandardScaler(), build_logistic_regression(c_value=1.0, max_iter=1000, random_state=42))
    pipe.fit(X[tr_idx], y[tr_idx])
    probs = pipe.predict_proba(X[te_idx])[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    feat_cond = estimate_feature_conditioning(X[tr_idx].tolist()).to_dict()
    shadow = RegimeAwareOptimizerRouter().route(
        {"uses_heldout": False, "runtime_ms": feat_cond["runtime_ms"], "metrics": {"feature_condition_ratio": feat_cond}},
        WorkloadProfile(is_full_batch=True, is_deterministic=True, dim=X.shape[1], n_samples=len(tr_idx)),
        evidence_refs=[f"dataset:{ds_sha[:12]}"],
    )

    with tempfile.TemporaryDirectory(prefix="amde_kaggle_ex_") as td:
        sub_path = Path(td) / "submission.csv"
        ids = [f"row_{int(i)}" for i in te_idx]
        sub_check = write_validated_submission_csv(
            sub_path,
            id_col="id",
            ids=ids,
            pred_col="target_prob",
            preds=probs.tolist(),
            min_value=0.0,
            max_value=1.0,
        )
        sub_sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()

    receipt = {
        "example": "kaggle_tabular_breast_cancer_bsd3",
        "dataset_license": "BSD-3-Clause (built-in scikit-learn)",
        "dataset_sha256": ds_sha,
        "train_rows": int(len(tr_idx)),
        "eval_rows": int(len(te_idx)),
        "metrics": {
            "roc_auc": round(float(roc_auc_score(y[te_idx], probs)), 5),
            "accuracy": round(float(accuracy_score(y[te_idx], preds)), 5),
            "brier": round(float(brier_score_loss(y[te_idx], probs)), 5),
        },
        "shadow_router": {"regime": shadow.regime, "status": shadow.status, "recommended_optimizer": shadow.chosen_optimizer},
        "submission_validation": sub_check,
        "submission_sha256": sub_sha,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "peak_rss_mb": ResourceControllerV2().verify_enforcement().to_dict()["peak_rss_mb"],
        "compliance_checks_count": len(competition_compliance_checklist()["mandatory_checks"]),
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
