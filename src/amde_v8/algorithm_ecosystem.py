"""Phase AK: Expanded Real Algorithm Ecosystem (lazy adapters + pure-Python optimizers).

Covers:
- Tabular supervised estimators (linear, Ridge, Lasso, ElasticNet, LogReg, NB, KNN, SVM,
  DT, RF, ET, GB, HistGB, MLP + optional LightGBM, XGBoost, CatBoost).
- Feature engineering (strict train-fit/transform: impute, scale, poly, MI, PCA, SVD).
- Unsupervised learning (KMeans, MiniBatchKMeans, GMM, Agglomerative, DBSCAN, Spectral,
  IsolationForest, LOF, EllipticEnvelope) with unsupervised metrics (silhouette,
  Davies-Bouldin, Calinski-Harabasz — never classification accuracy!).
- Pure-Python deterministic optimizers (SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam,
  AdamW, AMSGrad, CoordinateDescent, RandomSearch, DifferentialEvolution,
  EvolutionStrategy, ParticleSwarm, PatternSearch, SuccessiveHalving, Pareto front).

Zero eager heavy-ML imports at module import time (`PR-010`).
"""

from __future__ import annotations

import importlib.util
import math
import random
from typing import Any, Callable, Sequence

from amde_v75.core import ValidationError

_SUPERVISED_CLF_IDS = (
    "ridge_clf",
    "logistic_regression",
    "gaussian_nb",
    "knn",
    "svm",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "hist_gradient_boosting",
    "mlp",
    "lightgbm",
    "xgboost",
    "catboost",
)

_SUPERVISED_REG_IDS = (
    "linear_regression",
    "ridge",
    "lasso",
    "elastic_net",
    "knn",
    "svr",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "hist_gradient_boosting",
    "mlp",
    "lightgbm",
    "xgboost",
    "catboost",
)

_UNSUPERVISED_IDS = (
    "kmeans",
    "minibatch_kmeans",
    "gmm",
    "agglomerative",
    "dbscan",
    "spectral",
    "isolation_forest",
    "lof",
    "elliptic_envelope",
)


def list_algorithm_families() -> dict[str, dict[str, Any]]:
    has = {p: importlib.util.find_spec(p) is not None for p in ("sklearn", "lightgbm", "xgboost", "catboost")}
    return {
        "supervised_classification": {
            "algorithms": list(_SUPERVISED_CLF_IDS),
            "optional_available": {k: has[k] for k in ("lightgbm", "xgboost", "catboost")},
        },
        "supervised_regression": {
            "algorithms": list(_SUPERVISED_REG_IDS),
            "optional_available": {k: has[k] for k in ("lightgbm", "xgboost", "catboost")},
        },
        "unsupervised": {"algorithms": list(_UNSUPERVISED_IDS), "sklearn_available": has["sklearn"]},
        "optimizers_stdlib": {
            "gradient": ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw", "amsgrad", "coordinate_descent"],
            "derivative_free": ["random_search", "differential_evolution", "evolution_strategy", "particle_swarm", "pattern_search"],
            "multi_fidelity": ["successive_halving"],
            "multi_objective": ["pareto_frontier"],
        },
    }


def _make_clf(algo_id: str, seed: int) -> Any:
    import sklearn
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    sk_ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2] if p.isdigit())
    lr_kw: dict[str, Any] = {"max_iter": 500, "random_state": seed}
    if sk_ver >= (1, 10):
        lr_kw["alpha"] = 1.0
    else:
        lr_kw["C"] = 1.0

    mapping: dict[str, Callable[[], Any]] = {
        "ridge_clf": lambda: make_pipeline(StandardScaler(), RidgeClassifier()),
        "logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(**lr_kw)),
        "gaussian_nb": lambda: GaussianNB(),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "svm": lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
        "decision_tree": lambda: DecisionTreeClassifier(random_state=seed),
        "random_forest": lambda: RandomForestClassifier(n_estimators=50, random_state=seed),
        "extra_trees": lambda: ExtraTreesClassifier(n_estimators=50, random_state=seed),
        "gradient_boosting": lambda: GradientBoostingClassifier(n_estimators=50, random_state=seed),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=60, random_state=seed),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=seed)),
    }
    if algo_id in mapping:
        return mapping[algo_id]()
    if algo_id == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(n_estimators=50, random_state=seed, verbosity=-1)
    if algo_id == "xgboost":
        import xgboost as xgb

        return xgb.XGBClassifier(n_estimators=50, random_state=seed, eval_metric="logloss", verbosity=0)
    if algo_id == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(iterations=50, random_seed=seed, verbose=0, allow_writing_files=False)
    raise ValidationError(f"Unknown classification algorithm: {algo_id!r}")


def _make_reg(
    algo_id: str,
    seed: int,
    *,
    n_jobs: int = 1,
    max_estimators: int | None = None,
    catboost_dir: str | None = None,
) -> Any:
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        GradientBoostingRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor

    n_est = 50 if max_estimators is None else max(5, int(max_estimators))
    hgb_iter = 60 if max_estimators is None else max(10, int(max_estimators))
    jobs = max(1, int(n_jobs))

    mapping: dict[str, Callable[[], Any]] = {
        "linear_regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "lasso": lambda: make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=2000)),
        "elastic_net": lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, max_iter=2000)),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, n_jobs=jobs)),
        "svr": lambda: make_pipeline(StandardScaler(), SVR()),
        "decision_tree": lambda: DecisionTreeRegressor(random_state=seed),
        "random_forest": lambda: RandomForestRegressor(n_estimators=n_est, random_state=seed, n_jobs=jobs),
        "extra_trees": lambda: ExtraTreesRegressor(n_estimators=n_est, random_state=seed, n_jobs=jobs),
        "gradient_boosting": lambda: GradientBoostingRegressor(n_estimators=n_est, random_state=seed),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=hgb_iter, random_state=seed),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=400, random_state=seed)),
    }
    if algo_id in mapping:
        return mapping[algo_id]()
    if algo_id == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(n_estimators=n_est, random_state=seed, n_jobs=jobs, verbosity=-1)
    if algo_id == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(n_estimators=n_est, random_state=seed, n_jobs=jobs, verbosity=0)
    if algo_id == "catboost":
        from catboost import CatBoostRegressor

        cb_kw: dict[str, Any] = {"iterations": n_est, "random_seed": seed, "thread_count": jobs, "verbose": 0}
        if catboost_dir is not None:
            cb_kw["train_dir"] = catboost_dir
        else:
            cb_kw["allow_writing_files"] = False
        return CatBoostRegressor(**cb_kw)
    raise ValidationError(f"Unknown regression algorithm: {algo_id!r}")


def run_supervised_eval(
    algo_id: str,
    task: str,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit and evaluate a real supervised estimator on held-out data."""
    import time
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

    t0 = time.perf_counter()
    if task == "classification":
        model = _make_clf(algo_id, seed)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "algo_id": algo_id,
            "task": task,
            "accuracy": round(float(accuracy_score(y_test, pred)), 6),
            "f1_macro": round(float(f1_score(y_test, pred, average="macro")), 6),
            "elapsed_ms": round(elapsed_ms, 3),
        }
    if task == "regression":
        model = _make_reg(algo_id, seed)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rmse = math.sqrt(float(mean_squared_error(y_test, pred)))
        return {
            "algo_id": algo_id,
            "task": task,
            "rmse": round(rmse, 6),
            "mae": round(float(mean_absolute_error(y_test, pred)), 6),
            "r2": round(float(r2_score(y_test, pred)), 6),
            "elapsed_ms": round(elapsed_ms, 3),
        }
    raise ValidationError(f"Unsupported supervised task: {task!r}")


def build_feature_pipeline(X_train: Any, y_train: Any, X_test: Any, *, method: str = "pca", k: int = 4) -> tuple[Any, Any]:
    """Strict train-fit / test-transform feature engineering."""
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    if method == "pca":
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(n_components=k))
        return pipe.fit_transform(X_train), pipe.transform(X_test)
    if method == "svd":
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), TruncatedSVD(n_components=k, random_state=42))
        return pipe.fit_transform(X_train), pipe.transform(X_test)
    if method == "mutual_info":
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SelectKBest(mutual_info_classif, k=k))
        return pipe.fit_transform(X_train, y_train), pipe.transform(X_test)
    if method == "poly":
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PolynomialFeatures(degree=2, include_bias=False))
        return pipe.fit_transform(X_train), pipe.transform(X_test)
    raise ValidationError(f"Unknown feature method: {method!r}")


def run_unsupervised_eval(algo_id: str, X: Any, *, n_clusters: int = 3, seed: int = 42) -> dict[str, Any]:
    """Run clustering or anomaly detection returning task-appropriate unsupervised metrics."""
    from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, MiniBatchKMeans, SpectralClustering
    from sklearn.covariance import EllipticEnvelope
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler

    Xs = StandardScaler().fit_transform(X)
    if algo_id in ("isolation_forest", "lof", "elliptic_envelope"):
        if algo_id == "isolation_forest":
            labels = IsolationForest(random_state=seed).fit_predict(Xs)
        elif algo_id == "lof":
            labels = LocalOutlierFactor().fit_predict(Xs)
        else:
            labels = EllipticEnvelope(random_state=seed).fit_predict(Xs)
        n_anom = int(sum(1 for l in labels if l == -1))
        return {"algo_id": algo_id, "kind": "anomaly_detection", "anomalies_flagged": n_anom, "n_samples": len(labels)}

    if algo_id == "kmeans":
        labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(Xs)
    elif algo_id == "minibatch_kmeans":
        labels = MiniBatchKMeans(n_clusters=n_clusters, n_init=5, random_state=seed).fit_predict(Xs)
    elif algo_id == "gmm":
        labels = GaussianMixture(n_components=n_clusters, random_state=seed).fit_predict(Xs)
    elif algo_id == "agglomerative":
        labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(Xs)
    elif algo_id == "dbscan":
        labels = DBSCAN(eps=1.2, min_samples=3).fit_predict(Xs)
    elif algo_id == "spectral":
        labels = SpectralClustering(n_clusters=n_clusters, random_state=seed, assign_labels="kmeans").fit_predict(Xs)
    else:
        raise ValidationError(f"Unknown unsupervised algorithm: {algo_id!r}")

    uniq = set(labels)
    metrics: dict[str, Any] = {"algo_id": algo_id, "kind": "clustering", "n_clusters_found": len(uniq)}
    if 1 < len(uniq) < len(labels):
        metrics["silhouette"] = round(float(silhouette_score(Xs, labels)), 6)
        metrics["davies_bouldin"] = round(float(davies_bouldin_score(Xs, labels)), 6)
        metrics["calinski_harabasz"] = round(float(calinski_harabasz_score(Xs, labels)), 4)
    return metrics


# ---------------------------------------------------------------------------
# Pure-Python deterministic optimization suite (Section 4.5)
# ---------------------------------------------------------------------------

def run_gradient_optimizer(
    method: str,
    grad_fn: Callable[[list[float]], list[float]],
    obj_fn: Callable[[list[float]], float],
    x0: Sequence[float],
    *,
    steps: int = 80,
    lr: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> dict[str, Any]:
    valid_methods = ("sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw", "amsgrad", "coordinate_descent")
    if method not in valid_methods:
        raise ValidationError(f"Unknown gradient optimizer: {method!r}")
    if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
        raise ValidationError("beta1 and beta2 must be in [0, 1)")
    x = [float(v) for v in x0]
    d = len(x)
    m = [0.0] * d
    v = [0.0] * d
    vhat = [0.0] * d
    for t in range(1, steps + 1):
        if method == "nesterov":
            look = [x[i] - beta1 * m[i] for i in range(d)]
            g = grad_fn(look)
        else:
            g = grad_fn(x)
        for i in range(d):
            if method == "sgd":
                x[i] -= lr * g[i]
            elif method in ("momentum", "nesterov"):
                m[i] = beta1 * m[i] + lr * g[i]
                x[i] -= m[i]
            elif method == "adagrad":
                v[i] += g[i] * g[i]
                x[i] -= lr * g[i] / (math.sqrt(v[i]) + eps)
            elif method == "rmsprop":
                v[i] = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i]
                x[i] -= lr * g[i] / (math.sqrt(v[i]) + eps)
            elif method in ("adam", "adamw", "amsgrad"):
                m[i] = beta1 * m[i] + (1.0 - beta1) * g[i]
                v[i] = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i]
                mh = m[i] / (1.0 - beta1 ** t)
                vh_raw = v[i] / (1.0 - beta2 ** t)
                if method == "amsgrad":
                    vhat[i] = max(vhat[i], vh_raw)
                    vh = vhat[i]
                else:
                    vh = vh_raw
                if method == "adamw":
                    x[i] *= (1.0 - lr * weight_decay)
                x[i] -= lr * mh / (math.sqrt(vh) + eps)
            elif method == "coordinate_descent":
                if i == (t - 1) % d:
                    x[i] -= lr * g[i]
            else:
                raise ValidationError(f"Unknown gradient optimizer: {method!r}")
    return {"method": method, "steps": steps, "x": x, "final_value": round(float(obj_fn(x)), 10)}


def run_derivative_free_optimizer(
    method: str,
    obj_fn: Callable[[list[float]], float],
    bounds: Sequence[tuple[float, float]],
    *,
    budget: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    d = len(bounds)
    if method == "random_search":
        best_x = [rng.uniform(lo, hi) for lo, hi in bounds]
        best_f = float(obj_fn(best_x))
        for _ in range(budget - 1):
            cand = [rng.uniform(lo, hi) for lo, hi in bounds]
            val = float(obj_fn(cand))
            if val < best_f:
                best_x, best_f = cand, val
        return {"method": method, "best_x": best_x, "final_value": round(best_f, 10), "evals": budget}

    if method == "pattern_search":
        x = [(lo + hi) * 0.5 for lo, hi in bounds]
        fx = float(obj_fn(x))
        step = 0.5
        evals = 1
        while evals < budget and step > 1e-6:
            improved = False
            for i in range(d):
                for sgn in (1.0, -1.0):
                    if evals >= budget:
                        break
                    cand = x[:]
                    cand[i] = max(bounds[i][0], min(bounds[i][1], cand[i] + sgn * step))
                    fv = float(obj_fn(cand))
                    evals += 1
                    if fv < fx:
                        x, fx = cand, fv
                        improved = True
            if not improved:
                step *= 0.5
        return {"method": method, "best_x": x, "final_value": round(fx, 10), "evals": evals}

    if method in ("differential_evolution", "evolution_strategy", "particle_swarm"):
        pop_n = min(12, max(6, budget // 8))
        pop = [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(pop_n)]
        fits = [float(obj_fn(ind)) for ind in pop]
        evals = pop_n
        best_i = min(range(pop_n), key=lambda i: fits[i])
        best_x, best_f = pop[best_i][:], fits[best_i]
        vels = [[0.0] * d for _ in range(pop_n)]
        pbest = [p[:] for p in pop]
        pfits = fits[:]
        while evals < budget:
            for i in range(pop_n):
                if evals >= budget:
                    break
                if method == "differential_evolution":
                    idxs = [j for j in range(pop_n) if j != i]
                    a, b, c = rng.sample(idxs, 3)
                    cand = [
                        max(bounds[k][0], min(bounds[k][1], pop[a][k] + 0.7 * (pop[b][k] - pop[c][k])))
                        for k in range(d)
                    ]
                    fv = float(obj_fn(cand))
                    evals += 1
                    if fv < fits[i]:
                        pop[i], fits[i] = cand, fv
                        if fv < best_f:
                            best_x, best_f = cand[:], fv
                elif method == "evolution_strategy":
                    cand = [
                        max(bounds[k][0], min(bounds[k][1], best_x[k] + rng.gauss(0.0, 0.25 * (bounds[k][1] - bounds[k][0]) * (1.0 - evals / (budget + 1)))))
                        for k in range(d)
                    ]
                    fv = float(obj_fn(cand))
                    evals += 1
                    if fv < best_f:
                        best_x, best_f = cand[:], fv
                else:  # particle_swarm
                    for k in range(d):
                        vels[i][k] = 0.6 * vels[i][k] + 1.4 * rng.random() * (pbest[i][k] - pop[i][k]) + 1.4 * rng.random() * (best_x[k] - pop[i][k])
                        pop[i][k] = max(bounds[k][0], min(bounds[k][1], pop[i][k] + vels[i][k]))
                    fv = float(obj_fn(pop[i]))
                    evals += 1
                    if fv < pfits[i]:
                        pbest[i], pfits[i] = pop[i][:], fv
                        if fv < best_f:
                            best_x, best_f = pop[i][:], fv
        return {"method": method, "best_x": best_x, "final_value": round(best_f, 10), "evals": evals}
    raise ValidationError(f"Unknown derivative-free optimizer: {method!r}")


def successive_halving(
    candidates: Sequence[str],
    eval_fn: Callable[[str, int], float],
    *,
    min_resource: int = 1,
    eta: int = 2,
    maximize: bool = True,
) -> list[dict[str, Any]]:
    if isinstance(min_resource, bool) or not isinstance(min_resource, int) or min_resource < 1:
        raise ValidationError("min_resource must be an integer >= 1")
    if isinstance(eta, bool) or not isinstance(eta, int) or eta < 2:
        raise ValidationError("eta must be an integer >= 2")
    active = list(candidates)
    r = min_resource
    history: list[dict[str, Any]] = []
    while active:
        scored = [(c, float(eval_fn(c, r))) for c in active]
        scored.sort(key=lambda kv: (-kv[1] if maximize else kv[1], kv[0]))
        history.append({"resource": r, "results": [{"id": c, "score": round(s, 6)} for c, s in scored]})
        if len(scored) == 1:
            break
        keep = max(1, len(scored) // eta)
        active = [c for c, _ in scored[:keep]]
        r *= eta
    return history


def pareto_frontier(points: Sequence[dict[str, Any]], keys_minimize: Sequence[str]) -> list[dict[str, Any]]:
    """Return non-dominated Pareto points minimizing all specified metric keys."""
    front: list[dict[str, Any]] = []
    for i, pi in enumerate(points):
        dominated = False
        for j, pj in enumerate(points):
            if i == j:
                continue
            if all(pj[k] <= pi[k] for k in keys_minimize) and any(pj[k] < pi[k] for k in keys_minimize):
                dominated = True
                break
        if not dominated:
            front.append(dict(pi))
    return front


def run_voting_ensemble_eval(
    algo_ids: Sequence[str],
    task: str,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Held-out evaluation of a diverse CPU soft-voting (clf) or mean (reg) ensemble."""
    import time
    from sklearn.ensemble import VotingClassifier, VotingRegressor
    from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score

    t0 = time.perf_counter()
    if len(algo_ids) < 2:
        raise ValidationError("Ensemble requires at least 2 diverse algorithms")
    if task == "classification":
        ests = [(aid, _make_clf(aid, seed)) for aid in algo_ids]
        ens = VotingClassifier(estimators=ests, voting="soft")
        ens.fit(X_train, y_train)
        pred = ens.predict(X_test)
        return {
            "algo_id": f"ensemble:{'+'.join(algo_ids)}",
            "task": task,
            "accuracy": round(float(accuracy_score(y_test, pred)), 6),
            "f1_macro": round(float(f1_score(y_test, pred, average="macro")), 6),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if task == "regression":
        ests = [(aid, _make_reg(aid, seed)) for aid in algo_ids]
        ens = VotingRegressor(estimators=ests)
        ens.fit(X_train, y_train)
        pred = ens.predict(X_test)
        return {
            "algo_id": f"ensemble:{'+'.join(algo_ids)}",
            "task": task,
            "rmse": round(math.sqrt(float(mean_squared_error(y_test, pred))), 6),
            "r2": round(float(r2_score(y_test, pred)), 6),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    raise ValidationError(f"Unsupported ensemble task: {task!r}")


def _project_simplex(v: Any) -> Any:
    """Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    import numpy as np

    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.full(len(v), 1.0 / len(v), dtype=np.float64)
    rho = int(ind[cond][-1])
    theta = float(cssv[cond][-1]) / float(rho)
    return np.maximum(v - theta, 0.0)


def _caruana_regression_weights(
    oof_preds: dict[str, list[float]],
    y_true: Sequence[float],
    *,
    max_steps: int = 20,
    mode: str = "greedy",
    early_stop: bool = True,
) -> dict[str, float]:
    """Leak-free ensemble weight selection minimizing OOF RMSE (`greedy` or convex `simplex`).

    Default `mode="greedy", early_stop=True` preserves exact numerical parity with the
    legacy pure-Python Caruana loop while accelerating large OOF matrices (~10x) via
    optional lazy NumPy. `mode="simplex"` solves exact non-negative sum-to-1 MSE via
    accelerated projected gradient (FISTA) on the probability simplex.
    """
    if mode not in ("greedy", "simplex"):
        raise ValidationError(f"Unsupported ensemble weight mode: {mode!r}")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValidationError(f"max_steps must be a positive integer, got {max_steps!r}")
    names = sorted(oof_preds)
    n = len(y_true)
    if not names or n == 0:
        raise ValidationError("Cannot compute ensemble weights on empty OOF predictions")
    if any(len(oof_preds[k]) != n for k in names):
        raise ValidationError("OOF prediction lengths must all match y_true length")

    from amde_v8.modalities import require_finite_real

    try:
        import numpy as np  # lazy optional acceleration (zero eager import)
    except ImportError:
        np = None  # type: ignore[assignment]

    def _to_clean_array(seq: Sequence[Any], label: str) -> Any:
        if np is not None and isinstance(seq, np.ndarray):
            if seq.dtype.kind not in ("i", "u", "f"):
                raise ValidationError(f"{label} must contain real numbers, got dtype {seq.dtype}")
            arr = seq.astype(np.float64, copy=False)
            if not np.all(np.isfinite(arr)):
                raise ValidationError(f"{label} must be finite")
            return arr
        # Fast exact-type check avoids per-element ABC dispatch while still rejecting bool/np.bool_/str.
        if all((type(v) is float or type(v) is int) for v in seq):
            if np is not None:
                try:
                    arr = np.asarray(seq, dtype=np.float64)
                except OverflowError as exc:
                    raise ValidationError(f"{label} cannot convert to finite float64: {exc}") from exc
                if not np.all(np.isfinite(arr)):
                    raise ValidationError(f"{label} must be finite")
                return arr
            return [require_finite_real(v, label) for v in seq]
        cleaned = [require_finite_real(v, label) for v in seq]
        return np.asarray(cleaned, dtype=np.float64) if np is not None else cleaned

    if np is not None:
        P = np.column_stack([_to_clean_array(oof_preds[k], f"oof_preds[{k!r}]") for k in names])
        yv = _to_clean_array(y_true, "y_true")
        if mode == "simplex":
            k = len(names)
            if k == 1:
                return {names[0]: 1.0}
            # Work on residuals E = P - y (valid on simplex since sum(w) = 1),
            # rescaled by max(|E|) to prevent 1e200 overflow and 1e-10 underflow.
            E = P - yv[:, None]
            if not np.all(np.isfinite(E)):
                raise ValidationError("OOF residual matrix overflowed float64 range")
            scale = float(np.max(np.abs(E)))
            if not math.isfinite(scale) or scale == 0.0:
                return {nm: (1.0 if i == 0 else 0.0) for i, nm in enumerate(names)}
            Es = E / scale
            single_mses = np.mean(Es * Es, axis=0)
            best_single_idx = int(np.argmin(single_mses))
            H = (Es.T @ Es) / float(n)
            lip = float(np.linalg.norm(H, ord=2))
            if not math.isfinite(lip) or lip <= 1e-18:
                return {nm: (1.0 if i == best_single_idx else 0.0) for i, nm in enumerate(names)}
            w = np.full(k, 1.0 / k, dtype=np.float64)
            z = w.copy()
            t = 1.0
            for _ in range(2000):
                grad = H @ z
                w_next = _project_simplex(z - grad / lip)
                diff = w_next - w
                if float(np.linalg.norm(diff, ord=1)) < 1e-12:
                    w = w_next
                    break
                # Adaptive gradient restart eliminates oscillation on ill-conditioned collinear OOF.
                if float(np.dot(grad, diff)) > 0.0:
                    z = w_next.copy()
                    t = 1.0
                else:
                    t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
                    z = w_next + ((t - 1.0) / t_next) * diff
                    t = t_next
                w = w_next
            w_sum = float(w.sum())
            if not math.isfinite(w_sum) or w_sum <= 0.0:
                return {nm: (1.0 if i == best_single_idx else 0.0) for i, nm in enumerate(names)}
            w = w / w_sum
            opt_mse = float(w @ (H @ w))
            best_s_mse = float(H[best_single_idx, best_single_idx])
            if not math.isfinite(opt_mse) or opt_mse > best_s_mse + 1e-12:
                return {nm: (1.0 if i == best_single_idx else 0.0) for i, nm in enumerate(names)}
            return {nm: round(float(w[i]), 6) for i, nm in enumerate(names)}

        counts_np = np.zeros(len(names), dtype=np.int64)
        running_np = np.zeros(n, dtype=np.float64)
        best_rmse = math.inf
        for step in range(1, max_steps + 1):
            cand = (running_np[:, None] + P) / float(step) - yv[:, None]
            rmses = np.sqrt(np.mean(cand * cand, axis=0))
            best_idx = int(np.argmin(rmses))
            cand_best_rmse = float(rmses[best_idx])
            if early_stop and step > 1 and cand_best_rmse >= best_rmse - 1e-9:
                break
            counts_np[best_idx] += 1
            running_np += P[:, best_idx]
            best_rmse = cand_best_rmse
        total = int(counts_np.sum())
        if total == 0:
            single_rmses = np.sqrt(np.mean((P - yv[:, None]) ** 2, axis=0))
            best_idx = int(np.argmin(single_rmses))
            return {nm: (1.0 if i == best_idx else 0.0) for i, nm in enumerate(names)}
        return {nm: round(int(counts_np[i]) / total, 6) for i, nm in enumerate(names)}

    if mode == "simplex":
        raise ValidationError("mode='simplex' requires NumPy")
    y_clean = _to_clean_array(y_true, "y_true")
    oof_clean = {k: _to_clean_array(oof_preds[k], f"oof_preds[{k!r}]") for k in names}
    counts = {k: 0 for k in names}
    running = [0.0] * n
    best_rmse = math.inf
    for step in range(1, max_steps + 1):
        best_cand = None
        cand_best_rmse = math.inf
        for k in names:
            pk = oof_clean[k]
            mse = 0.0
            for i in range(n):
                diff = (running[i] + pk[i]) / step - y_clean[i]
                mse += diff * diff
            rmse = math.sqrt(mse / n)
            if rmse < cand_best_rmse:
                cand_best_rmse = rmse
                best_cand = k
        if best_cand is None:
            break
        if early_stop and step > 1 and cand_best_rmse >= best_rmse - 1e-9:
            break
        counts[best_cand] += 1
        pk = oof_clean[best_cand]
        for i in range(n):
            running[i] += pk[i]
        best_rmse = cand_best_rmse
    total = sum(counts.values())
    if total == 0:
        best_single = min(
            names,
            key=lambda k: math.sqrt(sum((oof_clean[k][i] - y_clean[i]) ** 2 for i in range(n)) / n),
        )
        return {k: (1.0 if k == best_single else 0.0) for k in names}
    return {k: round(counts[k] / total, 6) for k in names}


def run_oof_weighted_regression_ensemble(
    algo_ids: Sequence[str],
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    *,
    n_splits: int = 5,
    max_steps: int = 20,
    seed: int = 42,
    time_budget_s: float | None = None,
    max_oof_samples: int | None = None,
    n_jobs: int = 1,
    max_estimators: int | None = None,
) -> dict[str, Any]:
    """Leak-free, resource-aware OOF-weighted Caruana regression ensemble.

    All member selection, deterministic subsampling, and weighting execute strictly inside
    `X_train`/`y_train` — never inspecting `X_test`/`y_test`.

    Cooperative wall-clock checks (`time_budget_s`) occur between members and folds and
    before each final refit; they cannot forcibly preempt a blocking native `.fit()` call.
    Use external process-group isolation when strict hard termination is required.
    Explicitly reports `status` (`COMPLETED`, `PARTIAL_OOF_BUDGET_EXHAUSTED`,
    `FINAL_FIT_INCOMPLETE`, or `FALLBACK_RIDGE_BUDGET_EXHAUSTED`) so partial runs are
    never silently mislabeled as complete ensembles.
    """
    import tempfile
    import time
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import KFold

    t0 = time.perf_counter()
    deadline = (t0 + float(time_budget_s)) if time_budget_s is not None else None
    if time_budget_s is not None and float(time_budget_s) <= 0.0:
        raise ValidationError("time_budget_s must be > 0 when specified")
    if max_oof_samples is not None and int(max_oof_samples) < 4:
        raise ValidationError("max_oof_samples must be >= 4 when specified")
    if len(algo_ids) < 2:
        raise ValidationError("OOF weighted ensemble requires at least 2 candidate algorithms")

    Xtr = np.asarray(X_train, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=np.float64)
    Xte = np.asarray(X_test, dtype=np.float64)
    yte = np.asarray(y_test, dtype=np.float64)
    if Xtr.shape[0] < 4:
        raise ValidationError("Need at least 4 training rows for OOF weighted ensemble")
    if Xtr.shape[0] != ytr.shape[0] or Xte.shape[0] != yte.shape[0]:
        raise ValidationError("X/y row count mismatch in OOF weighted ensemble")

    full_train_rows = int(Xtr.shape[0])
    oof_subsampled = False
    if max_oof_samples is not None and full_train_rows > int(max_oof_samples):
        rng = np.random.default_rng(seed)
        sub_idx = np.sort(rng.choice(full_train_rows, size=int(max_oof_samples), replace=False))
        X_oof = Xtr[sub_idx]
        y_oof = ytr[sub_idx]
        oof_subsampled = True
    else:
        X_oof = Xtr
        y_oof = ytr

    oof_rows = int(X_oof.shape[0])
    k_folds = max(2, min(int(n_splits), oof_rows))
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
    folds = list(kf.split(X_oof))

    deadline_checks = 0
    budget_exhausted = False

    def _expired() -> bool:
        nonlocal deadline_checks, budget_exhausted
        if deadline is None:
            return False
        deadline_checks += 1
        if time.perf_counter() >= deadline:
            budget_exhausted = True
            return True
        return False

    completed_oof: dict[str, list[float]] = {}
    oof_rmse: dict[str, float] = {}
    skipped_oof_members: list[str] = []
    partial_oof_member: str | None = None

    with tempfile.TemporaryDirectory(prefix="amde_cb_") as cb_tmp:
        for aid in algo_ids:
            if _expired():
                skipped_oof_members.append(aid)
                continue
            buf = np.empty(oof_rows, dtype=np.float64)
            filled = True
            for fold_idx, (tr_idx, va_idx) in enumerate(folds):
                if fold_idx > 0 and _expired():
                    partial_oof_member = aid
                    skipped_oof_members.append(aid)
                    filled = False
                    break
                est = _make_reg(
                    aid,
                    seed,
                    n_jobs=n_jobs,
                    max_estimators=max_estimators,
                    catboost_dir=f"{cb_tmp}/{aid}_f{fold_idx}" if aid == "catboost" else None,
                )
                est.fit(X_oof[tr_idx], y_oof[tr_idx])
                buf[va_idx] = np.asarray(est.predict(X_oof[va_idx]), dtype=np.float64)
            if filled:
                completed_oof[aid] = buf.tolist()
                oof_rmse[aid] = round(math.sqrt(float(mean_squared_error(y_oof, buf))), 6)

        # Fallback if cooperative deadline expired before ANY member finished all OOF folds.
        if not completed_oof:
            fb_est = _make_reg("ridge", seed, n_jobs=n_jobs)
            fb_est.fit(X_oof, y_oof)
            pred_fb = np.asarray(fb_est.predict(Xte), dtype=np.float64)
            return {
                "algo_id": "fallback:ridge_budget_exhausted",
                "task": "regression",
                "status": "FALLBACK_RIDGE_BUDGET_EXHAUSTED",
                "weights": {"ridge": 1.0},
                "oof_rmse_by_member": {},
                "completed_oof_members": [],
                "skipped_oof_members": skipped_oof_members,
                "partial_oof_member": partial_oof_member,
                "incomplete_final_members": [],
                "n_splits": k_folds,
                "full_train_rows": full_train_rows,
                "oof_sample_count": oof_rows,
                "final_fit_sample_count": oof_rows,
                "oof_subsampled": oof_subsampled,
                "budget_exhausted": True,
                "time_budget_s": time_budget_s,
                "n_jobs": max(1, int(n_jobs)),
                "max_estimators": max_estimators,
                "deadline_checks": deadline_checks,
                "rmse": round(math.sqrt(float(mean_squared_error(yte, pred_fb))), 6),
                "mae": round(float(mean_absolute_error(yte, pred_fb)), 6),
                "r2": round(float(r2_score(yte, pred_fb)), 6),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        weights = _caruana_regression_weights(completed_oof, y_oof.tolist(), max_steps=max_steps)

        # Use full X_train for final refit unless OOF already ran out of budget, in which case
        # use the smaller X_oof subset only when explicitly constrained by max_oof_samples.
        X_final, y_final = (X_oof, y_oof) if (budget_exhausted and oof_subsampled) else (Xtr, ytr)
        pred_test = np.zeros(len(yte), dtype=np.float64)
        active_members: list[str] = []
        incomplete_final_members: list[str] = []
        w_sum = 0.0
        for aid, w in weights.items():
            if w <= 0.0:
                continue
            if active_members and _expired():
                incomplete_final_members.append(aid)
                continue
            est = _make_reg(
                aid,
                seed,
                n_jobs=n_jobs,
                max_estimators=max_estimators,
                catboost_dir=f"{cb_tmp}/{aid}_final" if aid == "catboost" else None,
            )
            est.fit(X_final, y_final)
            pred_test += w * np.asarray(est.predict(Xte), dtype=np.float64)
            active_members.append(aid)
            w_sum += w
        if w_sum > 0.0:
            pred_test /= w_sum

    if incomplete_final_members:
        status = "FINAL_FIT_INCOMPLETE"
    elif skipped_oof_members:
        status = "PARTIAL_OOF_BUDGET_EXHAUSTED"
    else:
        status = "COMPLETED"

    return {
        "algo_id": f"oof_weighted:{'+'.join(active_members)}",
        "task": "regression",
        "status": status,
        "weights": weights,
        "oof_rmse_by_member": oof_rmse,
        "completed_oof_members": sorted(completed_oof),
        "skipped_oof_members": skipped_oof_members,
        "partial_oof_member": partial_oof_member,
        "incomplete_final_members": incomplete_final_members,
        "n_splits": k_folds,
        "full_train_rows": full_train_rows,
        "oof_sample_count": oof_rows,
        "final_fit_sample_count": int(X_final.shape[0]),
        "oof_subsampled": oof_subsampled,
        "budget_exhausted": budget_exhausted,
        "time_budget_s": time_budget_s,
        "n_jobs": max(1, int(n_jobs)),
        "max_estimators": max_estimators,
        "deadline_checks": deadline_checks,
        "rmse": round(math.sqrt(float(mean_squared_error(yte, pred_test))), 6),
        "mae": round(float(mean_absolute_error(yte, pred_test)), 6),
        "r2": round(float(r2_score(yte, pred_test)), 6),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def select_adaptive_caruana_budget(
    n_rows: int,
    n_features: int,
    *,
    time_budget_s: float = 8.0,
    memory_limit_mb: float = 512.0,
    n_candidates: int = 4,
) -> dict[str, Any]:
    """Deterministic, training-only resource policy for Caruana OOF regression.

    Accounts for rows, feature dimensionality, estimated dense float64 OOF/working-set
    memory, candidate count, and available wall-clock budget (never row count alone).
    """
    rows = max(1, int(n_rows))
    feats = max(1, int(n_features))
    cands = max(2, int(n_candidates))
    budget = max(0.1, float(time_budget_s))
    mem_mb = max(32.0, float(memory_limit_mb))

    # Estimate float64 matrix + OOF buffer + rough tree/ensemble overhead.
    raw_mb = (rows * feats * 8.0) / (1024.0 * 1024.0)
    est_work_mb = raw_mb * (2.5 + 0.35 * cands)
    complexity = rows * max(1, feats)

    if rows < 300 and complexity < 25_000 and budget >= 2.0:
        regime, folds, max_oof, max_est = "small", 5, None, 60
    elif est_work_mb > 0.35 * mem_mb or complexity > 200_000 or budget <= 4.0:
        regime, folds, max_oof, max_est = "constrained_or_large", 3, min(rows, 2000), 35
    elif complexity > 60_000 or feats > 60 or budget <= 8.0:
        regime, folds, max_oof, max_est = "medium_or_high_dim", 4, min(rows, 2500), 45
    else:
        regime, folds, max_oof, max_est = "standard", 4, min(rows, 4000), 50

    # Cap OOF rows further if high dimensionality pushes raw data over 15% of memory limit.
    if raw_mb > 0.15 * mem_mb and max_oof is not None:
        scale = (0.15 * mem_mb) / raw_mb
        max_oof = max(100, int(max_oof * scale))

    return {
        "regime": regime,
        "n_rows": rows,
        "n_features": feats,
        "n_candidates": cands,
        "estimated_working_mb": round(est_work_mb, 3),
        "raw_matrix_mb": round(raw_mb, 3),
        "n_splits": folds,
        "max_oof_samples": max_oof,
        "max_estimators": max_est,
        "time_budget_s": round(budget, 3),
        "memory_limit_mb": round(mem_mb, 1),
    }


__all__ = [
    "build_feature_pipeline",
    "list_algorithm_families",
    "pareto_frontier",
    "run_derivative_free_optimizer",
    "run_gradient_optimizer",
    "run_oof_weighted_regression_ensemble",
    "run_supervised_eval",
    "run_unsupervised_eval",
    "run_voting_ensemble_eval",
    "select_adaptive_caruana_budget",
    "successive_halving",
]
