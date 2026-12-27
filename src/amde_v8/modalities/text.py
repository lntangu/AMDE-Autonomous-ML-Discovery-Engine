"""Phase AI.1: Text Modality Pipeline (stdlib TF-IDF, n-grams, retrieval, classification, clustering, anomaly)."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Sequence

from amde_v75.core import ValidationError
from amde_v8.modalities import ModalityResult, accuracy, cosine_sim, l2_normalize, macro_f1

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str, *, ngram_range: tuple[int, int] = (1, 1)) -> list[str]:
    base = _TOKEN_RE.findall(text.lower())
    lo, hi = ngram_range
    if lo < 1 or hi < lo:
        raise ValidationError(f"Invalid ngram_range: {ngram_range!r}")
    tokens: list[str] = []
    for n in range(lo, hi + 1):
        for i in range(max(0, len(base) - n + 1)):
            tokens.append("_".join(base[i : i + n]))
    return tokens


class TfidfVectorizerLite:
    """Leak-free train-fit / transform TF-IDF vectorizer (zero external dependencies)."""

    def __init__(self, *, ngram_range: tuple[int, int] = (1, 2), max_features: int = 512) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vocab_: dict[str, int] = {}
        self.idf_: list[float] = []
        self._fitted: bool = False

    def fit(self, docs: Sequence[str]) -> "TfidfVectorizerLite":
        if isinstance(self.max_features, bool) or not isinstance(self.max_features, int) or self.max_features < 1:
            raise ValidationError(f"max_features must be an integer >= 1, got {self.max_features!r}")
        if not docs:
            raise ValidationError("Cannot fit TF-IDF on empty corpus")
        df: Counter[str] = Counter()
        tf_total: Counter[str] = Counter()
        for doc in docs:
            toks = tokenize(doc, ngram_range=self.ngram_range)
            tf_total.update(toks)
            for tok in set(toks):
                df[tok] += 1
        selected = [t for t, _ in sorted(tf_total.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_features]]
        self.vocab_ = {t: i for i, t in enumerate(selected)}
        n_docs = len(docs)
        self.idf_ = [math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in selected]
        self._fitted = True
        return self

    def transform(self, docs: Sequence[str]) -> list[list[float]]:
        if not self._fitted:
            raise ValidationError("TfidfVectorizerLite must be fitted before transform")
        out: list[list[float]] = []
        dim = len(self.vocab_)
        for doc in docs:
            counts = Counter(tokenize(doc, ngram_range=self.ngram_range))
            vec = [0.0] * dim
            for tok, cnt in counts.items():
                idx = self.vocab_.get(tok)
                if idx is not None:
                    vec[idx] = (1.0 + math.log(cnt)) * self.idf_[idx]
            out.append(l2_normalize(vec))
        return out


def classify_text(
    train_docs: Sequence[str],
    train_labels: Sequence[Any],
    test_docs: Sequence[str],
    test_labels: Sequence[Any] | None = None,
) -> ModalityResult:
    vec = TfidfVectorizerLite().fit(train_docs)
    X_tr = vec.transform(train_docs)
    X_te = vec.transform(test_docs)
    buckets: dict[Any, list[list[float]]] = {}
    for xi, yi in zip(X_tr, train_labels, strict=True):
        buckets.setdefault(yi, []).append(xi)
    centroids: dict[Any, list[float]] = {}
    for lbl, group in buckets.items():
        dim = len(group[0])
        c = [sum(g[j] for g in group) / len(group) for j in range(dim)]
        centroids[lbl] = l2_normalize(c)
    labels_sorted = sorted(centroids.keys(), key=str)
    preds = [max(labels_sorted, key=lambda l: cosine_sim(xi, centroids[l])) for xi in X_te]
    metrics: dict[str, Any] = {"n_train": len(train_docs), "n_test": len(test_docs), "vocab_size": len(vec.vocab_)}
    if test_labels is not None:
        metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
        metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
    return ModalityResult("text", "classification", "amde.v8.text_tfidf_centroid", metrics, preds, len(vec.vocab_))


def retrieve_documents(query: str, corpus: Sequence[str], *, top_k: int = 3) -> list[dict[str, Any]]:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValidationError(f"top_k must be an integer >= 1, got {top_k!r}")
    vec = TfidfVectorizerLite().fit(list(corpus) + [query])
    doc_vecs = vec.transform(corpus)
    q_vec = vec.transform([query])[0]
    scored = [
        {"index": i, "score": round(cosine_sim(q_vec, dv), 6), "text": corpus[i]}
        for i, dv in enumerate(doc_vecs)
    ]
    scored.sort(key=lambda r: (-r["score"], r["index"]))
    return scored[:top_k]


def detect_text_anomalies(reference_docs: Sequence[str], candidate_docs: Sequence[str]) -> ModalityResult:
    vec = TfidfVectorizerLite().fit(reference_docs)
    ref_vecs = vec.transform(reference_docs)
    cand_vecs = vec.transform(candidate_docs)
    dim = len(vec.vocab_)
    centroid = l2_normalize([sum(v[j] for v in ref_vecs) / len(ref_vecs) for j in range(dim)])
    scores = [round(1.0 - cosine_sim(v, centroid), 6) for v in cand_vecs]
    return ModalityResult(
        "text",
        "anomaly_detection",
        "amde.v8.text_cosine_anomaly",
        {"mean_score": round(sum(scores) / max(1, len(scores)), 6), "max_score": max(scores, default=0.0)},
        scores,
        dim,
    )


__all__ = [
    "TfidfVectorizerLite",
    "classify_text",
    "detect_text_anomalies",
    "retrieve_documents",
    "tokenize",
]
