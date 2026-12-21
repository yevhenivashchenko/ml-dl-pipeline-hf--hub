"""
Data Generation, Cleaning, Feature Engineering, and Preprocessing
=================================================================
Builds synthetic tabular datasets, applies outlier clipping and feature
engineering, splits data into train/test sets, and transforms features via
Scikit-Learn when available or a pure NumPy/Pandas fallback otherwise.
"""

from __future__ import annotations

import math
from typing import Any, List, Tuple

import numpy as np
import pandas as pd

from config import SKLEARN_AVAILABLE, PipelineConfig

if SKLEARN_AVAILABLE:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
else:
    ColumnTransformer = Any  # type: ignore[assignment,misc]


def generate_synthetic_dataset(config: PipelineConfig) -> pd.DataFrame:
    """Create a synthetic tabular dataset with missing values and non-linearities."""
    rng = np.random.default_rng(config.seed)
    n = config.n_samples

    feature_a = rng.normal(loc=10.0, scale=3.5, size=n)
    feature_b = rng.normal(loc=50.0, scale=15.0, size=n)
    feature_c = rng.lognormal(mean=2.0, sigma=0.6, size=n)
    feature_d = rng.uniform(low=-2.0, high=2.0, size=n)
    feature_e = rng.gamma(shape=2.0, scale=1.5, size=n)

    segments = rng.choice(["starter", "growth", "enterprise"], size=n, p=[0.5, 0.3, 0.2])
    regions = rng.choice(["eu", "na", "apac", "latam"], size=n, p=[0.35, 0.35, 0.2, 0.1])
    channels = rng.choice(["organic", "paid_search", "referral", "email"], size=n)

    segment_boost = np.where(
        segments == "enterprise", 0.85, np.where(segments == "growth", 0.35, -0.25)
    )
    region_boost = np.where(
        regions == "na", 0.3, np.where(regions == "eu", 0.2, -0.15)
    )
    channel_boost = np.where(
        channels == "referral", 0.45, np.where(channels == "paid_search", -0.2, 0.05)
    )

    non_linear_signal = (
        0.32 * (feature_a - 10.0)
        - 0.025 * (feature_b - 50.0)
        + 0.45 * np.log1p(feature_c)
        + 0.75 * np.sin(feature_d * math.pi / 2.0)
        - 0.12 * ((feature_e - 3.0) ** 2)
        + segment_boost
        + region_boost
        + channel_boost
        + rng.normal(loc=0.0, scale=0.65, size=n)
    )

    probabilities = 1.0 / (1.0 + np.exp(-np.clip(non_linear_signal, -15.0, 15.0)))
    target = (rng.random(size=n) < probabilities).astype(np.int64)

    df = pd.DataFrame(
        {
            "feature_a": feature_a,
            "feature_b": feature_b,
            "feature_c": feature_c,
            "feature_d": feature_d,
            "feature_e": feature_e,
            "segment": segments,
            "region": regions,
            "channel": channels,
            config.target_col: target,
        }
    )

    # Inject controlled missing values (~3.5% numeric, ~2% categorical)
    for col in ["feature_a", "feature_b", "feature_e"]:
        missing_mask = rng.random(size=n) < 0.035
        df.loc[missing_mask, col] = np.nan

    cat_missing_mask = rng.random(size=n) < 0.02
    df.loc[cat_missing_mask, "channel"] = np.nan

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from the original numeric columns."""
    out = df.copy()
    if "feature_a" in out.columns and "feature_b" in out.columns:
        safe_b = out["feature_b"].replace(0.0, np.nan)
        out["ratio_ab"] = out["feature_a"] / safe_b
    if "feature_c" in out.columns:
        out["log_feature_c"] = np.log1p(np.clip(out["feature_c"], a_min=0.0, a_max=None))
    return out


def clean_outliers_iqr(
    df: pd.DataFrame, cols: List[str], factor: float = 3.0
) -> pd.DataFrame:
    """Clip extreme outliers using the interquartile range (IQR) rule."""
    cleaned = df.copy()
    for col in cols:
        if col not in cleaned.columns:
            continue
        series = pd.to_numeric(cleaned[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1 = float(np.percentile(series, 25))
        q3 = float(np.percentile(series, 75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").clip(
            lower=lower, upper=upper
        )
    return cleaned


class NumPyTabularPreprocessor:
    """Drop-in replacement for ColumnTransformer/Pipeline using pure NumPy + Pandas."""

    def __init__(self, numeric_cols: List[str], categorical_cols: List[str]) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.medians: dict[str, float] = {}
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self.cat_modes: dict[str, str] = {}
        self.cat_categories: dict[str, List[str]] = {}

    def fit(self, df: pd.DataFrame) -> "NumPyTabularPreprocessor":
        num_arrays: List[np.ndarray] = []
        for col in self.numeric_cols:
            s = pd.to_numeric(df[col], errors="coerce")
            med = float(np.nanmedian(s.to_numpy(dtype=np.float64)))
            if math.isnan(med):
                med = 0.0
            self.medians[col] = med
            filled = s.fillna(med).to_numpy(dtype=np.float64).reshape(-1, 1)
            num_arrays.append(filled)

        if num_arrays:
            num_mat = np.hstack(num_arrays)
            self.means = np.mean(num_mat, axis=0)
            self.stds = np.std(num_mat, axis=0)
            self.stds = np.where(self.stds < 1e-8, 1.0, self.stds)

        for col in self.categorical_cols:
            s = df[col].fillna("__MISSING__").astype(str)
            mode_val = str(s.mode().iloc[0]) if not s.mode().empty else "__MISSING__"
            self.cat_modes[col] = mode_val
            s_clean = s.replace("__MISSING__", mode_val)
            self.cat_categories[col] = sorted(s_clean.unique().tolist())

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks: List[np.ndarray] = []

        if self.numeric_cols:
            num_arrays: List[np.ndarray] = []
            for col in self.numeric_cols:
                med = self.medians.get(col, 0.0)
                s = pd.to_numeric(df[col], errors="coerce").fillna(med)
                num_arrays.append(s.to_numpy(dtype=np.float64).reshape(-1, 1))
            num_mat = np.hstack(num_arrays)
            if self.means is not None and self.stds is not None:
                num_mat = (num_mat - self.means) / self.stds
            blocks.append(num_mat)

        for col in self.categorical_cols:
            mode_val = self.cat_modes.get(col, "__MISSING__")
            cats = self.cat_categories.get(col, [])
            s = df[col].fillna(mode_val).astype(str).replace("__MISSING__", mode_val)
            vals = s.to_numpy()
            if cats:
                ohe = np.column_stack([(vals == c).astype(np.float64) for c in cats])
                blocks.append(ohe)

        if not blocks:
            return np.zeros((len(df), 0), dtype=np.float32)
        return np.hstack(blocks).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def _split_train_test(
    X: pd.DataFrame, y: np.ndarray, test_size: float, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    if SKLEARN_AVAILABLE:
        return train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )

    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    n_test = max(1, int(round(n * test_size)))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]


def prepare_splits(
    df: pd.DataFrame, config: PipelineConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Prepare transformed feature matrices X_train, X_test and targets y_train, y_test."""
    engineered = engineer_features(df)
    engineered = clean_outliers_iqr(engineered, config.numeric_cols, factor=3.5)

    feature_cols = config.feature_cols
    X = engineered[feature_cols]
    y = engineered[config.target_col].to_numpy(dtype=np.int64)

    X_train_raw, X_test_raw, y_train, y_test = _split_train_test(
        X, y, config.test_size, config.seed
    )

    if SKLEARN_AVAILABLE:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        preprocessor: Any = ColumnTransformer(
            [
                ("num", num_pipe, config.numeric_cols),
                ("cat", cat_pipe, config.categorical_cols),
            ],
            remainder="drop",
        )
        X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
        X_test = preprocessor.transform(X_test_raw).astype(np.float32)
    else:
        preprocessor = NumPyTabularPreprocessor(config.numeric_cols, config.categorical_cols)
        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)

    return X_train, X_test, y_train, y_test, preprocessor
