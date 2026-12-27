"""Phase AI.9: Cross-Modal Fusion (early, late, hybrid), Missing-Modality Fallback & Retrieval."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from amde_v75.core import ValidationError
from amde_v8.modalities import (
    ModalityResult,
    accuracy,
    cosine_sim,
    l2_normalize,
    macro_f1,
    nearest_centroid_fit,
    require_finite_real,
)


def _modality_confidence_scores(vec: Sequence[float], centroids: dict[Any, list[float]]) -> dict[Any, float]:
    keys = sorted(centroids.keys(), key=str)
    sims = {k: cosine_sim(vec, centroids[k]) for k in keys}
    # Softmax-like temperature-scaled score (explicitly NOT calibrated probability!)
    exps = {k: math.exp(3.0 * s) for k, s in sims.items()}
    z = sum(exps.values()) + 1e-12
    return {k: exps[k] / z for k in keys}


def fuse_multimodal_classify(
    train_modalities: Mapping[str, Sequence[Sequence[float] | None]],
    train_labels: Sequence[Any],
    test_modalities: Mapping[str, Sequence[Sequence[float] | None]],
    test_labels: Sequence[Any] | None = None,
    *,
    fusion: str = "hybrid",
    weights: Mapping[str, float] | None = None,
    embedding_space_ids: Mapping[str, str] | None = None,
    calibrator: Any | None = None,
    test_embedding_space_ids: Mapping[str, str] | None = None,
) -> ModalityResult:
    """Real early / late / hybrid multimodal classification with missing-modality masking."""
    if fusion not in ("early", "late", "hybrid"):
        raise ValidationError(f"Unsupported fusion mode: {fusion!r}")
    if embedding_space_ids is not None and test_embedding_space_ids is not None:
        for m, tr_sid in embedding_space_ids.items():
            te_sid = test_embedding_space_ids.get(m)
            if te_sid is not None and te_sid != tr_sid:
                raise ValidationError(f"Incompatible embedding_space_id for modality {m!r}: train={tr_sid!r} != test={te_sid!r}")
    mod_names = sorted(train_modalities.keys())
    if len(mod_names) < 2:
        raise ValidationError("Cross-modal fusion requires >= 2 modalities")
    missing_test_mods = [m for m in mod_names if m not in test_modalities]
    if missing_test_mods:
        raise ValidationError(f"test_modalities missing required modalities: {missing_test_mods}")
    n_tr = len(train_labels)
    te_lengths = {m: len(test_modalities[m]) for m in mod_names}
    if len(set(te_lengths.values())) != 1:
        raise ValidationError(f"test_modalities sample counts must match across modalities: {te_lengths}")
    n_te = te_lengths[mod_names[0]]
    if test_labels is not None and len(test_labels) != n_te:
        raise ValidationError(f"test_labels length {len(test_labels)} != test sample count {n_te}")
    mod_dims: dict[str, int] = {}
    centroids_per_mod: dict[str, dict[Any, list[float]]] = {}
    for m in mod_names:
        present = [(x, y) for x, y in zip(train_modalities[m], train_labels, strict=True) if x is not None]
        if not present:
            raise ValidationError(f"Modality {m!r} has no non-missing training samples")
        mod_dims[m] = len(present[0][0])
        if mod_dims[m] == 0:
            raise ValidationError(f"Modality {m!r} feature vectors must be non-empty")
        clean_tr_x: list[list[float]] = []
        clean_tr_y: list[Any] = []
        for x, y in present:
            if len(x) != mod_dims[m]:
                raise ValidationError(f"Inconsistent training feature dimension in modality {m!r}")
            clean_tr_x.append([require_finite_real(v, f"train.{m}") for v in x])
            clean_tr_y.append(y)
        for x in test_modalities[m]:
            if x is not None:
                if len(x) != mod_dims[m]:
                    raise ValidationError(f"Test feature dimension mismatch in modality {m!r}; expected {mod_dims[m]}")
                for v in x:
                    require_finite_real(v, f"test.{m}")
        centroids_per_mod[m] = nearest_centroid_fit(
            [l2_normalize(x) for x in clean_tr_x],
            clean_tr_y,
        )
    extra_w = sorted(set(weights or ()) - set(mod_names))
    if extra_w:
        raise ValidationError(f"Unknown modality fusion weights: {extra_w}")
    w_raw = {m: require_finite_real((weights or {}).get(m, 1.0), f"weights[{m!r}]", positive=True) for m in mod_names}
    # Scale positive weights by max so w_sum stays bounded in [1.0, len(mod_names)] (immune to 1e308 overflow).
    w_max = max(w_raw.values())
    w_map = {m: w / w_max for m, w in w_raw.items()}
    classes = sorted(set(train_labels), key=str)

    def _concat_early(sample_idx: int, src: Mapping[str, Sequence[Sequence[float] | None]]) -> list[float]:
        vec: list[float] = []
        for m in mod_names:
            x = src[m][sample_idx]
            if x is None:
                vec.extend([0.0] * mod_dims[m])
            else:
                nx = l2_normalize(x)
                vec.extend([v * w_map[m] for v in nx])
        return l2_normalize(vec)

    early_centroids = nearest_centroid_fit([_concat_early(i, train_modalities) for i in range(n_tr)], train_labels)

    preds: list[Any] = []
    missing_fallback_count = 0
    all_missing_fallback_count = 0
    raw_score_rows: list[list[float]] = []
    for i in range(n_te):
        present_mods = [m for m in mod_names if test_modalities[m][i] is not None]
        if len(present_mods) < len(mod_names):
            missing_fallback_count += 1
        if not present_mods:
            all_missing_fallback_count += 1
            preds.append(classes[0])
            raw_score_rows.append([1.0 / len(classes)] * len(classes))
            continue
        late_scores = {c: 0.0 for c in classes}
        w_sum = 0.0
        for m in present_mods:
            sc = _modality_confidence_scores(l2_normalize(test_modalities[m][i]), centroids_per_mod[m])
            for c in classes:
                late_scores[c] += w_map[m] * sc.get(c, 0.0)
            w_sum += w_map[m]
        for c in classes:
            late_scores[c] /= max(1e-12, w_sum)

        early_scores = _modality_confidence_scores(_concat_early(i, test_modalities), early_centroids)
        if fusion == "early":
            final_scores = early_scores
        elif fusion == "late":
            final_scores = late_scores
        else:
            final_scores = {c: 0.5 * early_scores[c] + 0.5 * late_scores[c] for c in classes}
        raw_score_rows.append([float(final_scores[c]) for c in classes])
        preds.append(max(classes, key=lambda c: final_scores[c]))

    scores_calibrated = False
    cal_probs: list[list[float]] | None = None
    if calibrator is not None and raw_score_rows:
        if not hasattr(calibrator, "predict_proba"):
            raise ValidationError("calibrator must expose predict_proba(prob_rows)")
        cal_probs = calibrator.predict_proba(raw_score_rows)
        scores_calibrated = bool(getattr(calibrator, "is_fitted", True))

    metrics: dict[str, Any] = {
        "fusion": fusion,
        "modalities": mod_names,
        "n_test": n_te,
        "missing_modality_samples_handled": missing_fallback_count,
        "all_missing_fallback_count": all_missing_fallback_count,
        "scores_calibrated": scores_calibrated,
    }
    if cal_probs is not None:
        metrics["calibrated_probs"] = [[round(float(v), 6) for v in row] for row in cal_probs]
    if test_labels is not None:
        metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
        metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
    return ModalityResult("multimodal", "classification", f"amde.v8.cross_modal_{fusion}", metrics, preds, sum(mod_dims.values()))


def cross_modal_retrieval(
    queries: Sequence[Sequence[float]],
    gallery: Sequence[Sequence[float]],
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate aligned cross-modal top-K retrieval (assuming aligned pair index i <-> i)."""
    if len(queries) != len(gallery) or not queries:
        raise ValidationError("Aligned cross-modal retrieval requires equal non-empty queries and gallery")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValidationError("top_k must be an integer >= 1")
    hits = 0
    mrr = 0.0
    for i, q in enumerate(queries):
        ranked = sorted(range(len(gallery)), key=lambda j: (-cosine_sim(q, gallery[j]), j))
        rank = ranked.index(i) + 1
        if rank <= top_k:
            hits += 1
        mrr += 1.0 / rank
    n = len(queries)
    return {"top_k": top_k, "recall_at_k": round(hits / n, 6), "mrr": round(mrr / n, 6), "n_queries": n}


def evaluate_modality_dropout(
    train_modalities: Mapping[str, Sequence[Sequence[float] | None]],
    train_labels: Sequence[Any],
    test_modalities: Mapping[str, Sequence[Sequence[float] | None]],
    test_labels: Sequence[Any],
    *,
    fusion: str = "hybrid",
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Stress-test fusion robustness by dropping each modality in turn against full-modality baseline."""
    full_res = fuse_multimodal_classify(
        train_modalities, train_labels, test_modalities, test_labels, fusion=fusion, weights=weights
    )
    n_te = int(full_res.metrics.get("n_test", 0))
    mod_names = sorted(train_modalities.keys())
    dropped: dict[str, dict[str, Any]] = {}
    for m in mod_names:
        masked = {k: ([None] * len(v) if k == m else v) for k, v in test_modalities.items()}
        r = fuse_multimodal_classify(
            train_modalities, train_labels, masked, test_labels, fusion=fusion, weights=weights
        )
        entry: dict[str, Any] = {
            "missing_modality_samples_handled": int(r.metrics.get("missing_modality_samples_handled", 0)),
            "all_missing_fallback_count": int(r.metrics.get("all_missing_fallback_count", 0)),
        }
        if n_te == 0:
            entry["metric_status"] = "NO_TEST_SAMPLES"
        else:
            entry["accuracy"] = r.metrics.get("accuracy")
            entry["f1_macro"] = r.metrics.get("f1_macro")
            entry["accuracy_delta_vs_full"] = round(
                float(r.metrics.get("accuracy", 0.0)) - float(full_res.metrics.get("accuracy", 0.0)), 6
            )
        dropped[m] = entry
    out: dict[str, Any] = {
        "fusion": fusion,
        "n_test": n_te,
        "scores_calibrated": False,
        "single_modality_dropped": dropped,
    }
    if n_te == 0:
        out["metric_status"] = "NO_TEST_SAMPLES"
    else:
        out["full_accuracy"] = full_res.metrics.get("accuracy")
        out["full_f1_macro"] = full_res.metrics.get("f1_macro")
    return out


__all__ = ["cross_modal_retrieval", "evaluate_modality_dropout", "fuse_multimodal_classify"]
