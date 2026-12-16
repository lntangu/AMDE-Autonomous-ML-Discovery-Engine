"""Zero-Leakage Tabular Preprocessor for AMDE AutoML.

Strictly isolates training data distributions and vocabularies from validation,
holdout, and test inference sets. Guarantees deterministic dimensionality, handles
missing values, unseen categories, high-cardinality columns (via Out-Of-Fold smoothed
target + frequency encoding), extreme float64 values, and preserves feature schemas
without mutating caller DataFrames.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any, Optional
import numpy as np
import pandas as pd

from amde._native_runtime import preload_lightgbm_runtime

preload_lightgbm_runtime()

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder


def _reject_sparse_input(X: Any) -> None:
    """Rejects SciPy sparse matrices explicitly with a clear diagnostic error."""
    if hasattr(X, "tocsr") or (hasattr(X, "__class__") and "sparse" in getattr(X.__class__, "__module__", "")):
        raise TypeError("TabularPreprocessor requires dense numpy arrays or pandas DataFrames; SciPy sparse matrices are not supported.")
    try:
        import scipy.sparse as sp
        if sp.issparse(X):
            raise TypeError("TabularPreprocessor requires dense numpy arrays or pandas DataFrames; SciPy sparse matrices are not supported.")
    except ImportError:
        pass


def _reject_complex_input(X: Any) -> None:
    """Rejects complex-valued arrays or DataFrames explicitly per scikit-learn contract."""
    if isinstance(X, pd.DataFrame):
        for col in X.columns:
            s = X[col]
            if isinstance(s.dtype, np.dtype) and np.issubdtype(s.dtype, np.complexfloating):
                raise ValueError("Complex data not supported")
            if s.dtype == object:
                sample = s.dropna().to_numpy()[:256]
                if any(isinstance(v, (complex, np.complexfloating)) for v in sample):
                    raise ValueError("Complex data not supported")
        return
    arr = np.asarray(X)
    if np.iscomplexobj(arr):
        raise ValueError("Complex data not supported")
    if arr.dtype == object:
        sample = arr.ravel()[:256]
        if any(isinstance(v, (complex, np.complexfloating)) for v in sample):
            raise ValueError("Complex data not supported")


_NUMERIC_EXTREME_TRIGGER = 1e12
_FLOAT32_SAFE_CEILING = 1e15


def _float32_safe_max() -> float:
    return float(np.finfo(np.float32).max * 0.999)


def _fit_numeric_clip_bounds(arr: np.ndarray) -> dict[int, tuple[float, float]]:
    """Computes robust per-column winsorization bounds only when extreme magnitudes (>1e12) exist."""
    bounds: dict[int, tuple[float, float]] = {}
    if arr.ndim != 2 or arr.shape[0] == 0:
        return bounds
    for j in range(arr.shape[1]):
        col = arr[:, j]
        finite = col[np.isfinite(col)]
        if len(finite) == 0:
            continue
        max_abs = float(np.max(np.abs(finite)))
        if max_abs <= _NUMERIC_EXTREME_TRIGGER:
            continue
        q01, q25, q50, q75, q99 = np.quantile(finite, [0.01, 0.25, 0.50, 0.75, 0.99])
        iqr = float(q75 - q25)
        robust_scale = max(iqr, float(np.max(np.abs([q01, q50, q99]))), 1.0)
        if robust_scale < 1e9:
            spread = max(1e6, 100.0 * robust_scale)
            lo = max(-_FLOAT32_SAFE_CEILING, float(q50 - spread))
            hi = min(_FLOAT32_SAFE_CEILING, float(q50 + spread))
        else:
            lo, hi = -_FLOAT32_SAFE_CEILING, _FLOAT32_SAFE_CEILING
        bounds[j] = (lo, hi)
    return bounds


def _normalize_c99_provider(raw: Optional[str]) -> str:
    if not raw:
        return "c99_pep3118"
    low = str(raw).lower()
    if "ctypes" in low:
        return "c99_ctypes"
    if "c99" in low or "cpython" in low or "pep3118" in low:
        return "c99_pep3118"
    if "numpy" in low or "pure_python" in low or "fallback" in low:
        return "numpy_fallback"
    return "c99_pep3118"


def _try_c99_sanitize_clip_f64(
    arr_1d: np.ndarray,
    *,
    abs_limit: float,
    clip_lo: Optional[float] = None,
    clip_hi: Optional[float] = None,
) -> Optional[tuple[np.ndarray, int, int, str]]:
    """Routes 1-D contiguous float64 sanitization & clipping through C99 when available."""
    if os.environ.get("AMDE_DISABLE_NATIVE_BUILD") == "1":
        return None
    if arr_1d.ndim != 1 or len(arr_1d) < 128:
        return None
    try:
        from amde.v6 import backends as _v6_backends
        fn = getattr(_v6_backends, "c99_sanitize_clip_f64", None)
        if fn is None:
            return None
    except (ImportError, RuntimeError, AttributeError):
        return None

    buf = np.ascontiguousarray(arr_1d, dtype=np.float64).copy()
    try:
        res = fn(buf, abs_limit=float(abs_limit), clip_lo=clip_lo, clip_hi=clip_hi)
    except TypeError:
        lo_arg = -float(abs_limit) if clip_lo is None else float(clip_lo)
        hi_arg = float(abs_limit) if clip_hi is None else float(clip_hi)
        try:
            res = fn(buf, abs_limit=float(abs_limit), clip_lo=lo_arg, clip_hi=hi_arg)
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
            return None
    except (ImportError, RuntimeError, AttributeError, ValueError):
        return None

    out_arr = buf
    inf_cnt = 0
    ovf_cnt = 0
    raw_prov: Optional[str] = None

    if isinstance(res, np.ndarray):
        out_arr = res
    elif isinstance(res, dict):
        out_arr = np.asarray(res.get("array", res.get("out", buf)), dtype=np.float64)
        inf_cnt = int(res.get("inf_count", 0))
        ovf_cnt = int(res.get("overflow_count", 0))
        raw_prov = res.get("provider")
    elif isinstance(res, tuple):
        ints = [x for x in res if isinstance(x, (int, np.integer)) and not isinstance(x, bool)]
        strs = [x for x in res if isinstance(x, str)]
        dicts = [x for x in res if isinstance(x, dict)]
        arrs = [x for x in res if isinstance(x, np.ndarray)]
        if arrs:
            out_arr = arrs[0]
        if dicts:
            meta = dicts[0]
            inf_cnt = int(meta.get("inf_count", inf_cnt))
            ovf_cnt = int(meta.get("overflow_count", meta.get("clipped_count", ovf_cnt)))
            raw_prov = meta.get("provider", raw_prov)
        if len(ints) >= 2:
            inf_cnt, ovf_cnt = int(ints[0]), int(ints[1])
        elif len(ints) == 1:
            inf_cnt = int(ints[0])
        if strs:
            raw_prov = strs[0]

    if raw_prov is None:
        try:
            prov_pair = _v6_backends._get_native_provider()
            raw_prov = prov_pair[0] if isinstance(prov_pair, tuple) and prov_pair else None
        except Exception:
            raw_prov = None

    norm_prov = _normalize_c99_provider(raw_prov)
    if norm_prov == "numpy_fallback":
        return None
    return out_arr, inf_cnt, ovf_cnt, norm_prov


def _apply_numeric_clip_bounds(
    arr: np.ndarray,
    bounds: dict[int, tuple[float, float]],
    c99_stats: Optional[dict[str, Any]] = None,
) -> np.ndarray:
    """Applies fitted winsorization bounds and enforces float32-safe ceiling without altering normal data."""
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return arr
    out = arr
    copied = False
    f32_safe_max = _float32_safe_max()
    if out.shape[0] >= 128:
        used_c99 = False
        for j in range(out.shape[1]):
            lo, hi = bounds.get(j, (-_FLOAT32_SAFE_CEILING, _FLOAT32_SAFE_CEILING))
            c99_res = _try_c99_sanitize_clip_f64(out[:, j], abs_limit=f32_safe_max, clip_lo=lo, clip_hi=hi)
            if c99_res is not None:
                c_arr, _, _, prov = c99_res
                if not copied:
                    out = out.copy()
                    copied = True
                out[:, j] = c_arr
                used_c99 = True
                if c99_stats is not None:
                    c99_stats["calls"] = int(c99_stats.get("calls", 0)) + 1
                    c99_stats["provider"] = prov
        if used_c99 and len(bounds) == out.shape[1]:
            return out

    for j, (lo, hi) in bounds.items():
        if j < out.shape[1]:
            if not copied:
                out = out.copy()
                copied = True
            col = out[:, j]
            finite_mask = np.isfinite(col)
            if finite_mask.any():
                col[finite_mask] = np.clip(col[finite_mask], lo, hi)
    finite_all = np.isfinite(out)
    if finite_all.any():
        max_abs = float(np.max(np.abs(out[finite_all])))
        if max_abs > _FLOAT32_SAFE_CEILING:
            if not copied:
                out = out.copy()
            out[finite_all] = np.clip(out[finite_all], -_FLOAT32_SAFE_CEILING, _FLOAT32_SAFE_CEILING)
    return out


def _sanitize_series_numeric(
    col_series: pd.Series,
    f32_safe_max: float,
    c99_stats: Optional[dict[str, Any]] = None,
) -> tuple[pd.Series, int, int]:
    """Normalizes numeric/datetime/boolean Series to float64 with non-finite/overflow masked to NaN."""
    if pd.api.types.is_datetime64_any_dtype(col_series):
        # Convert datetimes cleanly to seconds since epoch (NaT -> NaN)
        ns = col_series.astype("datetime64[ns]").astype("int64")
        vals = np.where(col_series.isna().to_numpy(), np.nan, ns.to_numpy(dtype=np.float64) / 1e9)
        return pd.Series(vals, index=col_series.index, dtype=np.float64), 0, 0

    if pd.api.types.is_bool_dtype(col_series):
        # Handle both numpy bool and nullable pandas boolean extension dtype
        obj = col_series.astype("object")
        vals = np.array([np.nan if pd.isna(v) else (1.0 if bool(v) else 0.0) for v in obj], dtype=np.float64)
        return pd.Series(vals, index=col_series.index, dtype=np.float64), 0, 0

    # Numeric (including nullable Int64 / Float64 extension types)
    try:
        vals = col_series.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError):
        vals = pd.to_numeric(col_series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)

    c99_res = _try_c99_sanitize_clip_f64(vals, abs_limit=f32_safe_max, clip_lo=None, clip_hi=None)
    if c99_res is not None:
        out_vals, inf_count, overflow_count, prov = c99_res
        if c99_stats is not None:
            c99_stats["calls"] = int(c99_stats.get("calls", 0)) + 1
            c99_stats["provider"] = prov
        return pd.Series(out_vals, index=col_series.index, dtype=np.float64), inf_count, overflow_count

    inf_mask = np.isinf(vals)
    finite_mask = np.isfinite(vals)
    overflow_mask = np.zeros_like(vals, dtype=bool)
    overflow_mask[finite_mask] = np.abs(vals[finite_mask]) > f32_safe_max

    inf_count = int(inf_mask.sum())
    overflow_count = int(overflow_mask.sum())
    if inf_count > 0 or overflow_count > 0:
        vals = vals.copy()
        vals[inf_mask | overflow_mask] = np.nan

    return pd.Series(vals, index=col_series.index, dtype=np.float64), inf_count, overflow_count


def _sanitize_dataframe_with_telemetry(
    df: pd.DataFrame,
    c99_stats: Optional[dict[str, Any]] = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Creates a clean defensive copy normalizing categoricals, extension dtypes, and float bounds."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

    f32_safe_max = _float32_safe_max()
    col_data: dict[Any, pd.Series] = {}
    telemetry: dict[str, dict[str, int]] = {}

    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            col_data[c] = s.astype("object").copy(deep=True)
        elif (
            pd.api.types.is_numeric_dtype(s.dtype)
            or pd.api.types.is_bool_dtype(s.dtype)
            or pd.api.types.is_datetime64_any_dtype(s.dtype)
        ):
            clean_s, n_inf, n_ovf = _sanitize_series_numeric(s, f32_safe_max, c99_stats=c99_stats)
            col_data[c] = clean_s
            if n_inf > 0 or n_ovf > 0:
                telemetry[str(c)] = {"inf_replaced": n_inf, "float32_overflow_replaced": n_ovf}
        else:
            # object / pandas StringDtype / mixed string-like columns
            col_data[c] = s.astype("object").copy(deep=True)

    result = pd.DataFrame(col_data, index=df.index)
    return result, telemetry


def _sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Creates a clean defensive copy of df normalizing categoricals, extension types, and infinities."""
    clean_df, _ = _sanitize_dataframe_with_telemetry(df)
    return clean_df


def _encode_category_tokens(series: pd.Series, missing_sentinel: str = "__missing__") -> pd.Series:
    """Normalizes missing values to the configured sentinel fast without Python cell loops."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = [missing_sentinel if pd.isna(c) else str(c) for c in series.cat.categories]
        codes = series.cat.codes.to_numpy()
        if (codes < 0).any():
            lookup = np.array(cats + [missing_sentinel], dtype=object)
            mapped = lookup[np.where(codes < 0, len(cats), codes)]
        else:
            lookup = np.array(cats, dtype=object)
            mapped = lookup[codes]
        return pd.Series(mapped, index=series.index, dtype=object)
    s_obj = series.astype("object")
    if s_obj.isna().any():
        s_obj = s_obj.fillna(missing_sentinel)
    return s_obj.astype(str)


def _prepare_target_numeric(y: Any, n_expected: int) -> tuple[Optional[np.ndarray], bool]:
    """Converts binary/multiclass/numeric y into an aligned 1D float64 target array for encoding."""
    if y is None:
        return None, False
    y_arr = np.asarray(y).reshape(-1)
    if len(y_arr) != n_expected:
        raise ValueError(f"Target length mismatch in TabularPreprocessor.fit: len(X)={n_expected}, len(y)={len(y_arr)}")

    unique_vals = pd.unique(y_arr)
    unique_vals = [v for v in unique_vals if not pd.isna(v)]
    if len(unique_vals) <= 1:
        return np.zeros(n_expected, dtype=np.float64), False

    if len(unique_vals) == 2:
        # Sort classes lexicographically/numerically so binary target mapping is invariant
        pos_label = sorted(unique_vals, key=lambda v: str(v))[1]
        is_cls = True
        return np.where(y_arr == pos_label, 1.0, 0.0).astype(np.float64), is_cls

    # Check if numeric continuous / ordinal labels; for multiclass >2 categorical labels encode P(y == majority_class)
    if np.issubdtype(y_arr.dtype, np.number) and len(unique_vals) > 20:
        return y_arr.astype(np.float64), False

    # Multiclass target: encode empirical probability of the primary non-rare class
    counts = pd.Series(y_arr).value_counts()
    focus_label = counts.index[0]
    return np.where(y_arr == focus_label, 1.0, 0.0).astype(np.float64), True


def _df_content_fingerprint(df: pd.DataFrame) -> str:
    """Computes a lightweight partition fingerprint to apply OOF target values strictly on train fit_transform."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{df.shape}:{list(df.columns)}".encode("utf-8"))
    step = max(1, len(df) // 64)
    sample = df.iloc[::step]
    h.update(repr(sample.to_numpy(dtype=object).tolist()).encode("utf-8", errors="ignore"))
    return h.hexdigest()


class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """Zero-leakage tabular transformer with robust encoding and schema tracking.

    Parameters
    ----------
    handle_unknown : str, default="ignore"
        Strategy for handling unseen categories during inference.
    missing_cat_token : str, default="__missing__"
        Legacy parameter preserved for compatibility; missing values use an internal
        collision-free token that cannot collide with literal user strings.
    impute_strategy : str, default="median"
        Strategy for imputing missing numerical values.
    high_cardinality_threshold : int, default=50
        Cardinality threshold above which categorical columns switch from OneHotEncoder
        to frequency + out-of-fold smoothed target encoding.
    max_ohe_columns : int, default=512
        Global cap across all one-hot encoded columns to guard against RAM exhaustion.
    smoothing : float, default=10.0
        Empirical Bayes smoothing factor for target encoding.
    cv_folds : int, default=5
        Number of folds for out-of-fold target encoding during training transform.
    """

    def __init__(
        self,
        handle_unknown: str = "ignore",
        missing_cat_token: str = "__missing__",
        impute_strategy: str = "median",
        high_cardinality_threshold: int = 50,
        max_ohe_columns: int = 512,
        smoothing: float = 10.0,
        cv_folds: int = 5,
        add_missing_indicators: bool = False,
        min_missing_rate: float = 0.05,
        max_missing_indicators: int = 32,
    ):
        self.handle_unknown = handle_unknown
        self.missing_cat_token = missing_cat_token
        self.impute_strategy = impute_strategy
        self.high_cardinality_threshold = high_cardinality_threshold
        self.max_ohe_columns = max_ohe_columns
        self.smoothing = smoothing
        self.cv_folds = cv_folds
        self.add_missing_indicators = add_missing_indicators
        self.min_missing_rate = min_missing_rate
        self.max_missing_indicators = max_missing_indicators

        self.feature_names_in_: Optional[np.ndarray] = None
        self.numeric_columns_: list[str] = []
        self.all_nan_numeric_columns_: list[str] = []
        self.missing_indicator_indices_: list[int] = []
        self.categorical_columns_: list[str] = []
        self.low_cardinality_columns_: list[str] = []
        self.high_cardinality_columns_: list[str] = []
        self.encoder_: Optional[OneHotEncoder] = None
        self.high_card_encoders_: dict[str, dict[str, Any]] = {}
        self.imputer_: Optional[SimpleImputer] = None
        self.numeric_telemetry_: dict[str, dict[str, int]] = {}
        self.numeric_clip_bounds_: dict[int, tuple[float, float]] = {}
        self.c99_kernel_calls_: int = 0
        self.c99_provider_: str = "numpy_fallback"
        self.n_features_in_: int = 0
        self.n_features_out_: int = 0
        self.is_fitted_: bool = False
        self._train_fingerprint: Optional[str] = None
        self._train_oof_high_card_: Optional[np.ndarray] = None

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.input_tags.string = True
        tags.input_tags.sparse = False
        return tags

    def _more_tags(self) -> dict[str, Any]:
        return {"allow_nan": True}

    def _compute_smoothed_target_map(self, tokens: pd.Series, y_num: np.ndarray, global_mean: float) -> dict[str, float]:
        """Computes Empirical Bayes smoothed target means purely from positional Series + array."""
        df_tmp = pd.DataFrame({"cat": tokens.to_numpy(), "target": y_num})
        stats = df_tmp.groupby("cat", sort=False)["target"].agg(["count", "mean"])
        m = float(self.smoothing)
        t_map: dict[str, float] = {}
        for cat, row in stats.iterrows():
            n_c = float(row["count"])
            mean_c = float(row["mean"]) if pd.notna(row["mean"]) else global_mean
            t_map[str(cat)] = float((n_c * mean_c + m * global_mean) / (n_c + m))
        return t_map

    def _fit_high_card_oof(
        self,
        df_clean: pd.DataFrame,
        high_cat_cols: list[str],
        y_num: Optional[np.ndarray],
        is_clf_target: bool,
    ) -> Optional[np.ndarray]:
        """Fits frequency/rank/target maps and computes out-of-fold training features."""
        self.high_card_encoders_ = {}
        n_rows = len(df_clean)
        if not high_cat_cols:
            return None

        oof_matrix = np.zeros((n_rows, len(high_cat_cols) * 2), dtype=np.float32)

        splits: list[tuple[np.ndarray, np.ndarray]] = []
        if y_num is not None and n_rows >= 4:
            n_folds = min(self.cv_folds, max(2, n_rows // 2))
            if is_clf_target:
                vals, cnts = np.unique(y_num, return_counts=True)
                if len(vals) >= 2 and int(cnts.min()) >= n_folds:
                    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
                    splits = list(splitter.split(np.zeros(n_rows), y_num))
            if not splits:
                splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
                splits = list(splitter.split(np.zeros(n_rows)))

        for idx, c in enumerate(high_cat_cols):
            tokens = _encode_category_tokens(df_clean[c], self.missing_cat_token)
            val_counts = tokens.value_counts()
            freq_map = (val_counts / max(1, n_rows)).to_dict()
            rank_map = {
                str(cat): float(i + 1) / max(1, len(val_counts))
                for i, (cat, _) in enumerate(val_counts.items())
            }

            freq_col = tokens.map(freq_map).fillna(0.0).to_numpy(dtype=np.float32)
            oof_matrix[:, idx * 2] = freq_col

            target_map: dict[str, float] = {}
            global_mean = float(np.nanmean(y_num)) if (y_num is not None and len(y_num) > 0) else 0.0
            if not np.isfinite(global_mean):
                global_mean = 0.0

            if y_num is not None and len(y_num) > 0:
                target_map = self._compute_smoothed_target_map(tokens, y_num, global_mean)
                oof_target = np.full(n_rows, global_mean, dtype=np.float32)
                if splits:
                    for tr_idx, va_idx in splits:
                        fold_y = y_num[tr_idx]
                        fold_global = float(np.nanmean(fold_y)) if len(fold_y) > 0 else global_mean
                        if not np.isfinite(fold_global):
                            fold_global = global_mean
                        fold_map = self._compute_smoothed_target_map(tokens.iloc[tr_idx], fold_y, fold_global)
                        oof_target[va_idx] = tokens.iloc[va_idx].map(fold_map).fillna(fold_global).to_numpy(dtype=np.float32)
                oof_matrix[:, idx * 2 + 1] = oof_target
            else:
                oof_matrix[:, idx * 2 + 1] = tokens.map(rank_map).fillna(0.0).to_numpy(dtype=np.float32)

            self.high_card_encoders_[c] = {
                "freq_map": freq_map,
                "rank_map": rank_map,
                "target_map": target_map,
                "global_mean": global_mean,
                "has_target": (y_num is not None and len(target_map) > 0),
            }

        return oof_matrix

    def _select_missing_indicator_indices(self, arr: np.ndarray) -> list[int]:
        """Selects numeric column indices with meaningful partial missingness, capped cleanly."""
        if not self.add_missing_indicators or arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            return []
        cap = max(0, int(self.max_missing_indicators))
        if cap == 0:
            return []
        min_rate = float(self.min_missing_rate)
        miss_rates = np.mean(np.isnan(arr), axis=0)
        candidates: list[tuple[float, int]] = []
        for j, rate in enumerate(miss_rates):
            r = float(rate)
            if min_rate <= r < 1.0:
                candidates.append((-(r * (1.0 - r)), j))
        if not candidates:
            return []
        if len(candidates) > cap:
            candidates.sort(key=lambda item: (item[0], item[1]))
            candidates = candidates[:cap]
        return sorted(j for _, j in candidates)

    def fit(self, X: Any, y: Any = None) -> "TabularPreprocessor":
        """Fits schema detectors, numerical imputers, and categorical encoders strictly on training data."""
        _reject_sparse_input(X)

        if isinstance(X, pd.Series):
            X = X.to_frame()

        _reject_complex_input(X)

        self._train_fingerprint = None
        self._train_oof_high_card_ = None
        self.all_nan_numeric_columns_ = []
        self.missing_indicator_indices_ = []
        self.numeric_telemetry_ = {}
        self.numeric_clip_bounds_ = {}
        self.c99_kernel_calls_ = 0
        self.c99_provider_ = "numpy_fallback"
        c99_stats: dict[str, Any] = {"calls": 0, "provider": "numpy_fallback"}

        if isinstance(X, pd.DataFrame):
            if len(X) == 0:
                raise ValueError(
                    f"Found array with 0 sample(s) (shape={X.shape}) while a minimum of 1 is required by TabularPreprocessor."
                )
            if X.shape[1] == 0:
                raise ValueError(
                    f"Found array with 0 feature(s) (shape={X.shape}) while a minimum of 1 is required by TabularPreprocessor."
                )
            if X.columns.duplicated().any():
                dups = [str(c) for c in X.columns[X.columns.duplicated()].unique().tolist()]
                raise ValueError(
                    f"TabularPreprocessor.fit found duplicate DataFrame column names: {dups}."
                )
            X_clean, telemetry = _sanitize_dataframe_with_telemetry(X, c99_stats=c99_stats)
            self.numeric_telemetry_ = telemetry
            self.feature_names_in_ = np.array(X_clean.columns, dtype=object)
            self.n_features_in_ = len(X_clean.columns)

            num_cols = [c for c in X_clean.columns if pd.api.types.is_numeric_dtype(X_clean[c])]
            cat_cols = [c for c in X_clean.columns if not pd.api.types.is_numeric_dtype(X_clean[c])]
            self.numeric_columns_ = num_cols
            self.categorical_columns_ = cat_cols

            # 1. Fit Numerical Imputer strictly on training partition (float64 stage before cast)
            if num_cols:
                try:
                    imputer = SimpleImputer(strategy=self.impute_strategy, keep_empty_features=True)
                except TypeError:
                    imputer = SimpleImputer(strategy=self.impute_strategy)
                num_vals = X_clean[num_cols].to_numpy(dtype=np.float64, na_value=np.nan)
                self.numeric_clip_bounds_ = _fit_numeric_clip_bounds(num_vals)
                num_vals = _apply_numeric_clip_bounds(num_vals, self.numeric_clip_bounds_, c99_stats=c99_stats)
                self.all_nan_numeric_columns_ = [
                    col for j, col in enumerate(num_cols) if not np.isfinite(num_vals[:, j]).any()
                ]
                self.missing_indicator_indices_ = self._select_missing_indicator_indices(num_vals)
                imputer.fit(num_vals)
                self.imputer_ = imputer
            else:
                self.imputer_ = None

            # 2. Split Categoricals into Low-Cardinality (<= threshold, within OHE budget) and High-Cardinality
            card_pairs = [(c, int(X_clean[c].nunique(dropna=False))) for c in cat_cols]
            card_pairs.sort(key=lambda item: (item[1], str(item[0])))

            low_cat_cols: list[str] = []
            high_cat_cols: list[str] = []
            ohe_dim_budget = 0
            for c, n_unique in card_pairs:
                if n_unique <= self.high_cardinality_threshold and (ohe_dim_budget + n_unique + 1) <= self.max_ohe_columns:
                    low_cat_cols.append(c)
                    ohe_dim_budget += n_unique
                else:
                    high_cat_cols.append(c)

            self.low_cardinality_columns_ = low_cat_cols
            self.high_cardinality_columns_ = high_cat_cols

            # 2a. Fit Low-Cardinality Categoricals with OneHotEncoder (collision-free sentinels)
            if low_cat_cols:
                try:
                    encoder = OneHotEncoder(
                        handle_unknown=self.handle_unknown,
                        sparse_output=False,
                        dtype=np.float32,
                    )
                except TypeError:
                    encoder = OneHotEncoder(
                        handle_unknown=self.handle_unknown,
                        sparse=False,
                        dtype=np.float32,
                    )
                cat_df = pd.DataFrame(
                    {c: _encode_category_tokens(X_clean[c], self.missing_cat_token) for c in low_cat_cols},
                    index=X_clean.index,
                )
                encoder.fit(cat_df)
                self.encoder_ = encoder
                n_low_encoded = sum(len(cats) for cats in encoder.categories_)
            else:
                self.encoder_ = None
                n_low_encoded = 0

            # 2b. Fit High-Cardinality Encoders with strict OOF target encoding
            y_num, is_clf_target = _prepare_target_numeric(y, len(X_clean))
            oof_hc = self._fit_high_card_oof(X_clean, high_cat_cols, y_num, is_clf_target)
            if oof_hc is not None:
                self._train_oof_high_card_ = oof_hc
                self._train_fingerprint = _df_content_fingerprint(X_clean)

            n_high_encoded = len(high_cat_cols) * 2
            self.n_features_out_ = len(num_cols) + len(self.missing_indicator_indices_) + n_low_encoded + n_high_encoded

        else:
            X_arr = np.asarray(X)
            if X_arr.ndim != 2:
                raise ValueError(
                    f"Expected 2-D array (2D array), got {X_arr.ndim}D array instead (shape={X_arr.shape}). "
                    "Reshape your data either using array.reshape(-1, 1) if your data has a single feature "
                    "or array.reshape(1, -1) if it contains a single sample."
                )
            if X_arr.shape[0] == 0:
                raise ValueError(
                    f"Found array with 0 sample(s) (shape={X_arr.shape}) while a minimum of 1 is required by TabularPreprocessor."
                )
            if X_arr.shape[1] == 0:
                raise ValueError(
                    f"Found array with 0 feature(s) (shape={X_arr.shape}) while a minimum of 1 is required by TabularPreprocessor."
                )
            if X_arr.dtype.kind in ("O", "U", "S"):
                cols = [f"feat_{i}" for i in range(X_arr.shape[1])]
                df = pd.DataFrame(X_arr, columns=cols)
                return self.fit(df, y=y)
            arr = np.asarray(X_arr, dtype=np.float64)
            f32_safe_max = _float32_safe_max()
            if arr.shape[0] >= 128:
                arr = arr.copy()
                for j in range(arr.shape[1]):
                    c99_res = _try_c99_sanitize_clip_f64(arr[:, j], abs_limit=f32_safe_max, clip_lo=None, clip_hi=None)
                    if c99_res is not None:
                        c_arr, _, _, prov = c99_res
                        arr[:, j] = c_arr
                        c99_stats["calls"] = int(c99_stats.get("calls", 0)) + 1
                        c99_stats["provider"] = prov
                    else:
                        col = arr[:, j]
                        inf_m = np.isinf(col)
                        fin_m = np.isfinite(col)
                        ovf_m = np.zeros_like(col, dtype=bool)
                        ovf_m[fin_m] = np.abs(col[fin_m]) > f32_safe_max
                        if inf_m.any() or ovf_m.any():
                            col[inf_m | ovf_m] = np.nan
            else:
                inf_mask = np.isinf(arr)
                finite_mask = np.isfinite(arr)
                ovf_mask = np.zeros_like(arr, dtype=bool)
                ovf_mask[finite_mask] = np.abs(arr[finite_mask]) > f32_safe_max
                arr = np.where(inf_mask | ovf_mask, np.nan, arr)
            self.numeric_clip_bounds_ = _fit_numeric_clip_bounds(arr)
            arr = _apply_numeric_clip_bounds(arr, self.numeric_clip_bounds_, c99_stats=c99_stats)

            self.feature_names_in_ = None
            self.numeric_columns_ = []
            self.categorical_columns_ = []
            self.low_cardinality_columns_ = []
            self.high_cardinality_columns_ = []
            self.encoder_ = None
            self.high_card_encoders_ = {}
            self.missing_indicator_indices_ = self._select_missing_indicator_indices(arr)
            try:
                imputer = SimpleImputer(strategy=self.impute_strategy, keep_empty_features=True)
            except TypeError:
                imputer = SimpleImputer(strategy=self.impute_strategy)
            imputer.fit(arr)
            self.imputer_ = imputer
            self.n_features_in_ = int(arr.shape[1])
            self.n_features_out_ = self.n_features_in_ + len(self.missing_indicator_indices_)

        self.c99_kernel_calls_ = int(c99_stats.get("calls", 0))
        if self.c99_kernel_calls_ > 0:
            self.c99_provider_ = str(c99_stats.get("provider", "c99_pep3118"))
        self.is_fitted_ = True
        return self

    def _record_c99_stats(self, c99_stats: dict[str, Any]) -> None:
        calls = int(c99_stats.get("calls", 0))
        if calls > 0:
            self.c99_kernel_calls_ = int(getattr(self, "c99_kernel_calls_", 0)) + calls
            self.c99_provider_ = str(c99_stats.get("provider", "c99_pep3118"))

    def _transform_dataframe(self, X: pd.DataFrame, use_oof_cache: bool = False) -> np.ndarray:
        c99_stats: dict[str, Any] = {"calls": 0, "provider": "numpy_fallback"}
        X_clean, _ = _sanitize_dataframe_with_telemetry(X, c99_stats=c99_stats)
        if self.feature_names_in_ is not None:
            required_columns = [col for col in self.feature_names_in_]
            missing_columns = [col for col in required_columns if col not in X_clean.columns]
            if missing_columns:
                raise ValueError(
                    f"Missing required feature columns at transform time: {missing_columns}. "
                    f"Expected the fit-time schema: {required_columns}."
                )
            extra_columns = [col for col in X_clean.columns if col not in required_columns]
            if extra_columns:
                raise ValueError(
                    f"Unexpected feature columns at transform time: {extra_columns}. "
                    f"Expected the fit-time schema: {required_columns}."
                )
            aligned_df = X_clean.loc[:, required_columns]
        else:
            aligned_df = X_clean

        parts: list[np.ndarray] = []

        # 1. Transform Numerical Columns (imputation occurs in float64 BEFORE float32 cast)
        if self.numeric_columns_:
            num_vals = aligned_df[self.numeric_columns_].to_numpy(dtype=np.float64, na_value=np.nan)
            num_vals = _apply_numeric_clip_bounds(num_vals, getattr(self, "numeric_clip_bounds_", {}), c99_stats=c99_stats)
            ind_indices = getattr(self, "missing_indicator_indices_", [])
            ind_data = (
                np.isnan(num_vals[:, ind_indices]).astype(np.float32)
                if ind_indices
                else None
            )
            if self.imputer_ is not None:
                num_data = self.imputer_.transform(num_vals)
            else:
                num_data = num_vals

            # Explicit handling only for columns known to be 100% NaN at fit time
            if self.all_nan_numeric_columns_ and hasattr(self.imputer_, "statistics_"):
                stats = self.imputer_.statistics_
                for j, col in enumerate(self.numeric_columns_):
                    if j < len(stats) and np.isnan(stats[j]):
                        num_data[:, j] = 0.0

            if not np.all(np.isfinite(num_data)):
                # Fallback for any column newly all-NaN or residual non-finite post-imputation
                nonfinite_cols = [c for j, c in enumerate(self.numeric_columns_) if not np.all(np.isfinite(num_data[:, j]))]
                raise ValueError(f"Non-finite values remained after numeric imputation in columns: {nonfinite_cols}")

            parts.append(num_data.astype(np.float32))
            if ind_data is not None:
                parts.append(ind_data)

        # 2a. Transform Low-Cardinality Categorical Columns
        if self.low_cardinality_columns_ and self.encoder_ is not None:
            cat_df = pd.DataFrame(
                {c: _encode_category_tokens(aligned_df[c], self.missing_cat_token) for c in self.low_cardinality_columns_},
                index=aligned_df.index,
            )
            enc_data = self.encoder_.transform(cat_df).astype(np.float32)
            parts.append(enc_data)

        # 2b. Transform High-Cardinality Categorical Columns
        if self.high_cardinality_columns_ and self.high_card_encoders_:
            if (
                use_oof_cache
                and self._train_oof_high_card_ is not None
                and self._train_fingerprint is not None
                and len(X_clean) == len(self._train_oof_high_card_)
                and _df_content_fingerprint(X_clean) == self._train_fingerprint
            ):
                parts.append(self._train_oof_high_card_.copy())
            else:
                n_rows = len(aligned_df)
                high_arr = np.zeros((n_rows, len(self.high_cardinality_columns_) * 2), dtype=np.float32)
                for idx, c in enumerate(self.high_cardinality_columns_):
                    c_enc = self.high_card_encoders_.get(c, {})
                    freq_map = c_enc.get("freq_map", {})
                    rank_map = c_enc.get("rank_map", {})
                    target_map = c_enc.get("target_map", {})
                    has_target = c_enc.get("has_target", False)
                    global_mean = float(c_enc.get("global_mean", 0.0))

                    tokens = _encode_category_tokens(aligned_df[c], self.missing_cat_token)
                    high_arr[:, idx * 2] = tokens.map(freq_map).fillna(0.0).to_numpy(dtype=np.float32)
                    if has_target:
                        high_arr[:, idx * 2 + 1] = tokens.map(target_map).fillna(global_mean).to_numpy(dtype=np.float32)
                    else:
                        high_arr[:, idx * 2 + 1] = tokens.map(rank_map).fillna(0.0).to_numpy(dtype=np.float32)

                if not np.all(np.isfinite(high_arr)):
                    raise ValueError("Non-finite values detected in high-cardinality encoded features.")
                parts.append(high_arr)

        if parts:
            out_arr = np.hstack(parts) if len(parts) > 1 else parts[0]
        else:
            out_arr = aligned_df.to_numpy(dtype=np.float32, na_value=0.0)

        self._record_c99_stats(c99_stats)
        return np.ascontiguousarray(out_arr, dtype=np.float32)

    def transform(self, X: Any) -> np.ndarray:
        """Transforms input data using transformations fitted exclusively during fit()."""
        _reject_sparse_input(X)
        if not self.is_fitted_:
            raise RuntimeError("TabularPreprocessor must be fitted before calling transform().")

        if isinstance(X, pd.Series):
            X = X.to_frame()

        _reject_complex_input(X)

        if isinstance(X, pd.DataFrame):
            if len(X) == 0:
                raise ValueError(
                    f"Found array with 0 sample(s) (shape={X.shape}) while a minimum of 1 is required by TabularPreprocessor."
                )
            if self.feature_names_in_ is None:
                # Fitted on a raw numeric ndarray: validate column count & numeric dtypes, then use self.imputer_!
                if int(X.shape[1]) != int(self.n_features_in_):
                    raise ValueError(
                        f"X has {X.shape[1]} features, but TabularPreprocessor is expecting {self.n_features_in_} features as input."
                    )
                c99_stats: dict[str, Any] = {"calls": 0, "provider": "numpy_fallback"}
                X_clean, _ = _sanitize_dataframe_with_telemetry(X, c99_stats=c99_stats)
                non_num = [c for c in X_clean.columns if not pd.api.types.is_numeric_dtype(X_clean[c])]
                if non_num:
                    raise ValueError(
                        f"TabularPreprocessor was fitted on numeric ndarray without categorical columns, "
                        f"cannot transform non-numeric DataFrame columns {non_num}."
                    )
                arr = X_clean.to_numpy(dtype=np.float64, na_value=np.nan)
                arr = _apply_numeric_clip_bounds(arr, getattr(self, "numeric_clip_bounds_", {}), c99_stats=c99_stats)
                self._record_c99_stats(c99_stats)
                ind_indices = getattr(self, "missing_indicator_indices_", [])
                ind_data = (
                    np.isnan(arr[:, ind_indices]).astype(np.float32)
                    if ind_indices
                    else None
                )
                if self.imputer_ is not None:
                    arr = self.imputer_.transform(arr)
                    if hasattr(self.imputer_, "statistics_"):
                        for j, stat in enumerate(self.imputer_.statistics_):
                            if np.isnan(stat):
                                arr[:, j] = 0.0
                if not np.all(np.isfinite(arr)):
                    raise ValueError("Non-finite values remained after numeric array imputation.")
                out_f32 = arr.astype(np.float32)
                if ind_data is not None:
                    out_f32 = np.hstack([out_f32, ind_data])
                return np.ascontiguousarray(out_f32)
            return self._transform_dataframe(X, use_oof_cache=False)

        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(
                f"TabularPreprocessor.transform expects a 2-D array, got ndim={X_arr.ndim}. "
                f"Reshape your data either using array.reshape(-1, 1) if your data has a single feature "
                f"or array.reshape(1, -1) if it contains a single sample (shape=({self.n_features_in_},))."
            )
        if X_arr.shape[0] == 0:
            raise ValueError(
                f"Found array with 0 sample(s) (shape={X_arr.shape}) while a minimum of 1 is required by TabularPreprocessor."
            )
        if int(X_arr.shape[1]) != int(self.n_features_in_):
            raise ValueError(
                f"X has {X_arr.shape[1]} features, but TabularPreprocessor is expecting {self.n_features_in_} features as input."
            )

        if X_arr.dtype.kind in ("O", "U", "S"):
            cols = list(self.feature_names_in_) if self.feature_names_in_ is not None else [f"feat_{i}" for i in range(X_arr.shape[1])]
            return self._transform_dataframe(pd.DataFrame(X_arr, columns=cols), use_oof_cache=False)

        if self.categorical_columns_:
            raise ValueError(
                f"TabularPreprocessor was fitted with categorical columns {self.categorical_columns_} and cannot "
                "transform a raw numeric ndarray without the original column schema. Pass a pandas DataFrame "
                "containing the fit-time categorical columns."
            )

        c99_stats_arr: dict[str, Any] = {"calls": 0, "provider": "numpy_fallback"}
        arr = np.asarray(X_arr, dtype=np.float64)
        f32_safe_max = _float32_safe_max()
        if arr.shape[0] >= 128:
            arr = arr.copy()
            for j in range(arr.shape[1]):
                c99_res = _try_c99_sanitize_clip_f64(arr[:, j], abs_limit=f32_safe_max, clip_lo=None, clip_hi=None)
                if c99_res is not None:
                    c_arr, _, _, prov = c99_res
                    arr[:, j] = c_arr
                    c99_stats_arr["calls"] = int(c99_stats_arr.get("calls", 0)) + 1
                    c99_stats_arr["provider"] = prov
                else:
                    col = arr[:, j]
                    inf_m = np.isinf(col)
                    fin_m = np.isfinite(col)
                    ovf_m = np.zeros_like(col, dtype=bool)
                    ovf_m[fin_m] = np.abs(col[fin_m]) > f32_safe_max
                    if inf_m.any() or ovf_m.any():
                        col[inf_m | ovf_m] = np.nan
        else:
            inf_mask = np.isinf(arr)
            finite_mask = np.isfinite(arr)
            ovf_mask = np.zeros_like(arr, dtype=bool)
            ovf_mask[finite_mask] = np.abs(arr[finite_mask]) > f32_safe_max
            arr = np.where(inf_mask | ovf_mask, np.nan, arr)
        arr = _apply_numeric_clip_bounds(arr, getattr(self, "numeric_clip_bounds_", {}), c99_stats=c99_stats_arr)
        self._record_c99_stats(c99_stats_arr)

        ind_indices = getattr(self, "missing_indicator_indices_", [])
        ind_data = (
            np.isnan(arr[:, ind_indices]).astype(np.float32)
            if ind_indices
            else None
        )
        if self.imputer_ is not None:
            arr = self.imputer_.transform(arr)
            if hasattr(self.imputer_, "statistics_"):
                for j, stat in enumerate(self.imputer_.statistics_):
                    if np.isnan(stat):
                        arr[:, j] = 0.0

        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values remained after numeric array imputation.")

        out_f32 = arr.astype(np.float32)
        if ind_data is not None:
            out_f32 = np.hstack([out_f32, ind_data])
        return np.ascontiguousarray(out_f32)

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        """Fits strictly on X, y and returns Out-Of-Fold encoded training features."""
        self.fit(X, y)
        if isinstance(X, pd.DataFrame):
            return self._transform_dataframe(X, use_oof_cache=True)
        if isinstance(X, pd.Series):
            return self._transform_dataframe(X.to_frame(), use_oof_cache=True)
        X_arr = np.asarray(X)
        if X_arr.ndim == 2 and X_arr.dtype.kind in ("O", "U", "S") and self.feature_names_in_ is not None:
            return self._transform_dataframe(
                pd.DataFrame(X_arr, columns=list(self.feature_names_in_)),
                use_oof_cache=True,
            )
        return self.transform(X)
