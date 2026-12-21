"""
ML & Deep Learning Data Pipeline (with pure NumPy/Pandas fallback)
==================================================================
Universal tabular data processing and classification pipeline designed to run
both in a full environment (NumPy, Pandas, Scikit-Learn, PyTorch, TensorFlow)
and in lightweight online sandboxes where some external packages are missing.
"""

from __future__ import annotations

import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Safe Scikit-Learn import
try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    SKLEARN_AVAILABLE = True
except ImportError:
    ColumnTransformer = Any  # type: ignore[assignment,misc]
    SimpleImputer = Any  # type: ignore[assignment,misc]
    OneHotEncoder = Any  # type: ignore[assignment,misc]
    StandardScaler = Any  # type: ignore[assignment,misc]
    Pipeline = Any  # type: ignore[assignment,misc]
    SKLEARN_AVAILABLE = False

# Safe PyTorch import
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    TensorDataset = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

# Safe TensorFlow / Keras import
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    TF_AVAILABLE = True
except ImportError:
    tf = None  # type: ignore[assignment]
    keras = None  # type: ignore[assignment]
    layers = None  # type: ignore[assignment]
    TF_AVAILABLE = False


# ==============================================================================
# 1. CONFIGURATION & LOGGING
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ml_dl_pipeline")


@dataclass
class PipelineConfig:
    """Parameters for data generation, preprocessing, training, and evaluation."""

    seed: int = 42
    n_samples: int = 2400
    test_size: float = 0.2
    cv_splits: int = 5

    batch_size: int = 64
    epochs: int = 25
    learning_rate: float = 1e-3
    hidden_dims: Tuple[int, int] = (64, 32)
    dropout_rate: float = 0.2
    validation_split: float = 0.15

    target_col: str = "target"
    numeric_cols: List[str] = field(
        default_factory=lambda: [
            "feature_a",
            "feature_b",
            "feature_c",
            "feature_d",
            "feature_e",
            "ratio_ab",
            "log_feature_c",
        ]
    )
    categorical_cols: List[str] = field(
        default_factory=lambda: ["segment", "region", "channel"]
    )


def set_global_seeds(seed: int) -> None:
    """Fix random number generator seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

    if TORCH_AVAILABLE and torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if TF_AVAILABLE and tf is not None:
        tf.random.set_seed(seed)


# ==============================================================================
# 2. SYNTHETIC DATASET GENERATION (NUMPY + PANDAS)
# ==============================================================================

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

    for col in ["feature_a", "feature_b", "feature_e"]:
        missing_mask = rng.random(size=n) < 0.035
        df.loc[missing_mask, col] = np.nan

    cat_missing_mask = rng.random(size=n) < 0.02
    df.loc[cat_missing_mask, "channel"] = np.nan

    return df


# ==============================================================================
# 3. DATA CLEANING & FEATURE ENGINEERING (PANDAS + NUMPY)
# ==============================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from the original numeric columns."""
    out = df.copy()
    safe_b = out["feature_b"].replace(0.0, np.nan)
    out["ratio_ab"] = out["feature_a"] / safe_b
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
        series = cleaned[col].dropna()
        if series.empty:
            continue
        q1 = float(np.percentile(series, 25))
        q3 = float(np.percentile(series, 75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
    return cleaned


class NumPyTabularPreprocessor:
    """Drop-in replacement for ColumnTransformer/Pipeline using pure NumPy + Pandas."""

    def __init__(self, numeric_cols: List[str], categorical_cols: List[str]) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.medians: Dict[str, float] = {}
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None
        self.cat_modes: Dict[str, str] = {}
        self.cat_categories: Dict[str, List[str]] = {}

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
    """Prepare feature matrices X_train, X_test and target vectors y_train, y_test."""
    engineered = engineer_features(df)
    engineered = clean_outliers_iqr(engineered, config.numeric_cols, factor=3.5)

    feature_cols = config.numeric_cols + config.categorical_cols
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


# ==============================================================================
# 4. METRICS & MODELS (SCIKIT-LEARN + NUMPY FALLBACK)
# ==============================================================================

def _fallback_roc_auc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Compute ROC-AUC using rank statistics (no sklearn dependency)."""
    pos = y_proba[y_true == 1]
    neg = y_proba[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Pairwise comparison accounting for ties
    diffs = pos[:, None] - neg[None, :]
    wins = np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)
    return float(wins / (len(pos) * len(neg)))


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    train_time_sec: float,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute classification metrics with a fallback when sklearn is unavailable."""
    y_pred = (y_proba >= threshold).astype(np.int64)
    if SKLEARN_AVAILABLE:
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_true, y_proba))
    else:
        tp = float(np.sum((y_true == 1) & (y_pred == 1)))
        tn = float(np.sum((y_true == 0) & (y_pred == 0)))
        fp = float(np.sum((y_true == 0) & (y_pred == 1)))
        fn = float(np.sum((y_true == 1) & (y_pred == 0)))
        acc = (tp + tn) / max(1.0, len(y_true))
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = (2 * prec * rec) / max(1e-8, prec + rec)
        auc = _fallback_roc_auc(y_true, y_proba)

    return {
        "model": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "train_time_sec": round(train_time_sec, 3),
    }


class NumPyLogisticClassifier:
    """Logistic regression with L2 regularization implemented in pure NumPy."""

    def __init__(self, lr: float = 0.05, l2: float = 1e-3, epochs: int = 400) -> None:
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.w: Optional[np.ndarray] = None
        self.b: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumPyLogisticClassifier":
        n, d = X.shape
        self.w = np.zeros(d, dtype=np.float64)
        self.b = 0.0
        y_f = y.astype(np.float64)

        for _ in range(self.epochs):
            logits = X @ self.w + self.b
            probs = self._sigmoid(logits)
            diff = probs - y_f
            grad_w = (X.T @ diff) / n + self.l2 * self.w
            grad_b = float(np.mean(diff))
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None
        p1 = self._sigmoid(X @ self.w + self.b)
        return np.column_stack([1.0 - p1, p1])


class NumPyMLPClassifier:
    """Two-layer perceptron with ReLU activation implemented in pure NumPy."""

    def __init__(
        self,
        hidden_dim: int = 32,
        lr: float = 0.01,
        epochs: int = 180,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.w1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.w2: Optional[np.ndarray] = None
        self.b2: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumPyMLPClassifier":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        h = self.hidden_dim
        self.w1 = rng.normal(0.0, math.sqrt(2.0 / max(1, d)), size=(d, h))
        self.b1 = np.zeros(h, dtype=np.float64)
        self.w2 = rng.normal(0.0, math.sqrt(1.0 / max(1, h)), size=(h, 1))
        self.b2 = 0.0
        y_col = y.astype(np.float64).reshape(-1, 1)

        for _ in range(self.epochs):
            z1 = X @ self.w1 + self.b1
            a1 = np.maximum(0.0, z1)
            z2 = a1 @ self.w2 + self.b2
            probs = self._sigmoid(z2)

            dz2 = (probs - y_col) / n
            dw2 = a1.T @ dz2 + 1e-4 * self.w2
            db2 = float(np.sum(dz2))

            da1 = dz2 @ self.w2.T
            dz1 = da1 * (z1 > 0.0)
            dw1 = X.T @ dz1 + 1e-4 * self.w1
            db1 = np.sum(dz1, axis=0)

            self.w2 -= self.lr * dw2
            self.b2 -= self.lr * db2
            self.w1 -= self.lr * dw1
            self.b1 -= self.lr * db1

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.w1 is not None and self.b1 is not None and self.w2 is not None
        a1 = np.maximum(0.0, X @ self.w1 + self.b1)
        p1 = self._sigmoid(a1 @ self.w2 + self.b2).reshape(-1)
        return np.column_stack([1.0 - p1, p1])


def train_classical_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: PipelineConfig,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Train Scikit-Learn models or pure NumPy fallback models."""
    results: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}

    if SKLEARN_AVAILABLE:
        models: Dict[str, Any] = {
            "LogReg (Sklearn)": LogisticRegression(max_iter=1000, random_state=config.seed),
            "RandomForest (Sklearn)": RandomForestClassifier(
                n_estimators=180,
                max_depth=10,
                min_samples_leaf=5,
                random_state=config.seed,
                n_jobs=-1,
            ),
            "GradBoosting (Sklearn)": GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=4,
                random_state=config.seed,
            ),
        }
        cv = StratifiedKFold(
            n_splits=config.cv_splits, shuffle=True, random_state=config.seed
        )

        for name, estimator in models.items():
            start = time.perf_counter()
            cv_scores = cross_val_score(
                estimator, X_train, y_train, cv=cv, scoring="roc_auc"
            )
            estimator.fit(X_train, y_train)
            elapsed = time.perf_counter() - start

            y_proba = estimator.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(name, y_test, y_proba, elapsed)
            metrics["cv_roc_auc_mean"] = round(float(np.mean(cv_scores)), 4)
            results.append(metrics)
            trained_models[name] = estimator
            logger.info(
                "%s | ROC-AUC: %.4f | F1: %.4f | CV AUC: %.4f",
                name,
                metrics["roc_auc"],
                metrics["f1"],
                metrics["cv_roc_auc_mean"],
            )
    else:
        logger.warning(
            "scikit-learn is not installed — running pure NumPy fallback models."
        )
        fallback_models: Dict[str, Any] = {
            "LogReg (NumPy Fallback)": NumPyLogisticClassifier(lr=0.08, epochs=450),
            "MLP (NumPy Fallback)": NumPyMLPClassifier(
                hidden_dim=32, lr=0.02, epochs=220, seed=config.seed
            ),
        }
        for name, est in fallback_models.items():
            start = time.perf_counter()
            est.fit(X_train, y_train)
            elapsed = time.perf_counter() - start
            y_proba = est.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(name, y_test, y_proba, elapsed)
            metrics["cv_roc_auc_mean"] = None
            results.append(metrics)
            trained_models[name] = est
            logger.info(
                "%s | ROC-AUC: %.4f | F1: %.4f",
                name,
                metrics["roc_auc"],
                metrics["f1"],
            )

    return results, trained_models


# ==============================================================================
# 5. PYTORCH NEURAL NETWORK
# ==============================================================================

if TORCH_AVAILABLE and nn is not None:

    class TabularMLP(nn.Module):
        """Multi-layer perceptron with BatchNorm, ReLU, and Dropout."""

        def __init__(
            self,
            input_dim: int,
            hidden_dims: Tuple[int, int] = (64, 32),
            dropout_rate: float = 0.2,
        ) -> None:
            super().__init__()
            h1, h2 = hidden_dims
            self.net = nn.Sequential(
                nn.Linear(input_dim, h1),
                nn.BatchNorm1d(h1),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(h1, h2),
                nn.BatchNorm1d(h2),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(h2, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x).squeeze(-1)

else:
    TabularMLP = None  # type: ignore[assignment,misc]


def train_pytorch_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: PipelineConfig,
) -> Tuple[Optional[Dict[str, Any]], Optional[Any]]:
    """Train the PyTorch model if the library is available."""
    if not TORCH_AVAILABLE or torch is None or TabularMLP is None:
        logger.warning("PyTorch is not installed — skipping PyTorch block.")
        return None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()

    n_total = len(X_train)
    n_val = max(1, int(n_total * config.validation_split))
    perm = np.random.default_rng(config.seed).permutation(n_total)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    train_ds = TensorDataset(
        torch.from_numpy(X_train[tr_idx]),
        torch.from_numpy(y_train[tr_idx].astype(np.float32)),
    )
    val_x = torch.from_numpy(X_train[val_idx]).to(device)
    val_y = torch.from_numpy(y_train[val_idx].astype(np.float32)).to(device)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)

    model = TabularMLP(
        input_dim=X_train.shape[1],
        hidden_dims=config.hidden_dims,
        dropout_rate=config.dropout_rate,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, Any]] = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = float(criterion(val_logits, val_y).item())

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    elapsed = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.from_numpy(X_test).to(device))
        y_proba = torch.sigmoid(test_logits).cpu().numpy()

    metrics = evaluate_predictions("MLP (PyTorch)", y_test, y_proba, elapsed)
    metrics["best_val_loss"] = round(best_val_loss, 4)
    return metrics, model


# ==============================================================================
# 6. TENSORFLOW / KERAS NEURAL NETWORK
# ==============================================================================

def build_keras_model(input_dim: int, config: PipelineConfig) -> Any:
    """Build a classification model using the Keras Sequential API."""
    h1, h2 = config.hidden_dims
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(h1, kernel_regularizer=keras.regularizers.l2(1e-4)),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(config.dropout_rate),
            layers.Dense(h2, kernel_regularizer=keras.regularizers.l2(1e-4)),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(config.dropout_rate),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def train_tensorflow_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: PipelineConfig,
) -> Tuple[Optional[Dict[str, Any]], Optional[Any]]:
    """Train the TensorFlow/Keras model if the library is available."""
    if not TF_AVAILABLE or keras is None or layers is None:
        logger.warning("TensorFlow is not installed — skipping TensorFlow block.")
        return None, None

    start = time.perf_counter()
    model = build_keras_model(X_train.shape[1], config)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
    ]
    history = model.fit(
        X_train,
        y_train.astype(np.float32),
        validation_split=config.validation_split,
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.perf_counter() - start
    y_proba = model.predict(X_test, verbose=0).reshape(-1)
    metrics = evaluate_predictions("MLP (TensorFlow/Keras)", y_test, y_proba, elapsed)
    val_losses = history.history.get("val_loss", [])
    if val_losses:
        metrics["best_val_loss"] = round(float(min(val_losses)), 4)
    return metrics, model


# ==============================================================================
# 7. UNIFIED INFERENCE & PIPELINE RUNNER
# ==============================================================================

def predict_new_records(
    records: List[Dict[str, Any]],
    preprocessor: Any,
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    config: PipelineConfig,
) -> pd.DataFrame:
    """Run a list of new records through preprocessing and the selected model."""
    raw_df = pd.DataFrame(records)
    engineered = engineer_features(raw_df)
    feature_cols = config.numeric_cols + config.categorical_cols

    for col in feature_cols:
        if col not in engineered.columns:
            engineered[col] = np.nan

    X_proc = preprocessor.transform(engineered[feature_cols]).astype(np.float32)
    probas = predict_proba_fn(X_proc)

    result_df = raw_df.copy()
    result_df["pred_probability"] = np.round(probas, 4)
    result_df["pred_class"] = (probas >= 0.5).astype(int)
    return result_df


def print_summary_table(results: List[Dict[str, Any]]) -> None:
    """Print a sorted summary table of metrics for all trained models."""
    if not results:
        logger.warning("No results to display.")
        return

    summary_df = pd.DataFrame(results).sort_values(by="roc_auc", ascending=False)
    print("\n" + "=" * 84)
    print("MODEL PERFORMANCE SUMMARY (SORTED BY ROC-AUC)")
    print("=" * 84)
    print(summary_df.to_string(index=False))
    print("=" * 84 + "\n")


def run_pipeline(config: Optional[PipelineConfig] = None) -> None:
    """Main entry point for the pipeline."""
    cfg = config or PipelineConfig()
    set_global_seeds(cfg.seed)

    logger.info("Starting ML & Deep Learning Data Pipeline...")
    logger.info(
        "Library availability -> NumPy: yes | Pandas: yes | Sklearn: %s | PyTorch: %s | TensorFlow: %s",
        SKLEARN_AVAILABLE,
        TORCH_AVAILABLE,
        TF_AVAILABLE,
    )

    df = generate_synthetic_dataset(cfg)
    X_train, X_test, y_train, y_test, preprocessor = prepare_splits(df, cfg)

    all_results: List[Dict[str, Any]] = []
    classical_results, classical_models = train_classical_models(
        X_train, y_train, X_test, y_test, cfg
    )
    all_results.extend(classical_results)

    torch_metrics, torch_model = train_pytorch_model(
        X_train, y_train, X_test, y_test, cfg
    )
    if torch_metrics is not None:
        all_results.append(torch_metrics)

    tf_metrics, tf_model = train_tensorflow_model(
        X_train, y_train, X_test, y_test, cfg
    )
    if tf_metrics is not None:
        all_results.append(tf_metrics)

    print_summary_table(all_results)

    best_row = max(all_results, key=lambda item: item["roc_auc"])
    best_name = best_row["model"]
    logger.info("Best model on test set: %s (ROC-AUC=%.4f)", best_name, best_row["roc_auc"])

    if best_name in classical_models:
        best_est = classical_models[best_name]
        proba_fn: Callable[[np.ndarray], np.ndarray] = (
            lambda x, est=best_est: est.predict_proba(x)[:, 1]
        )
    elif best_name == "MLP (PyTorch)" and torch_model is not None and torch is not None:
        torch_model.eval()

        def _torch_proba(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                logits = torch_model(torch.from_numpy(x))
                return torch.sigmoid(logits).cpu().numpy()

        proba_fn = _torch_proba
    elif best_name == "MLP (TensorFlow/Keras)" and tf_model is not None:
        proba_fn = lambda x, m=tf_model: m.predict(x, verbose=0).reshape(-1)
    else:
        first_est = next(iter(classical_models.values()))
        proba_fn = lambda x, est=first_est: est.predict_proba(x)[:, 1]

    sample_records = [
        {
            "feature_a": 12.4,
            "feature_b": 44.0,
            "feature_c": 14.2,
            "feature_d": 1.1,
            "feature_e": 2.8,
            "segment": "enterprise",
            "region": "na",
            "channel": "referral",
        },
        {
            "feature_a": 6.2,
            "feature_b": 68.5,
            "feature_c": 2.1,
            "feature_d": -1.4,
            "feature_e": 6.4,
            "segment": "starter",
            "region": "latam",
            "channel": "paid_search",
        },
    ]

    preds_df = predict_new_records(sample_records, preprocessor, proba_fn, cfg)
    print("SAMPLE PREDICTIONS ON NEW RECORDS:")
    print(preds_df.to_string(index=False))

    if SKLEARN_AVAILABLE and best_name in classical_models:
        y_best_pred = (proba_fn(X_test) >= 0.5).astype(int)
        print("\nDetailed classification report for the best model on the test set:")
        print(classification_report(y_test, y_best_pred, digits=4))


if __name__ == "__main__":
    run_pipeline()
