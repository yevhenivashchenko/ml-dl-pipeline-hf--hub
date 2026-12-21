"""
Models, Training Loops, and Evaluation Metrics
==============================================
Provides classification metrics, pure NumPy fallback models, Scikit-Learn
estimators, a PyTorch tabular neural network, and a TensorFlow/Keras model.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    SKLEARN_AVAILABLE,
    TF_AVAILABLE,
    TORCH_AVAILABLE,
    PipelineConfig,
    keras,
    layers,
    logger,
    nn,
    torch,
)

if SKLEARN_AVAILABLE:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score


def _fallback_roc_auc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Compute ROC-AUC via pairwise rank comparison without Scikit-Learn."""
    pos = y_proba[y_true == 1]
    neg = y_proba[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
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
    """Calculate standard binary classification metrics for predicted probabilities."""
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
    """L2-regularized logistic regression trained with batch gradient descent."""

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
    """Two-layer neural network with ReLU hidden activation in pure NumPy."""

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
    """Train Scikit-Learn classifiers or pure NumPy fallback models."""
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


if TORCH_AVAILABLE and nn is not None:

    class TabularMLP(nn.Module):
        """Multi-layer perceptron with BatchNorm, ReLU, and Dropout for tabular inputs."""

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
    """Train a PyTorch TabularMLP classifier if PyTorch is available."""
    if not TORCH_AVAILABLE or torch is None or TabularMLP is None:
        logger.warning("PyTorch is not installed — skipping PyTorch block.")
        return None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()

    n_total = len(X_train)
    n_val = max(1, int(n_total * config.validation_split))
    perm = np.random.default_rng(config.seed).permutation(n_total)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X_train[tr_idx]),
        torch.from_numpy(y_train[tr_idx].astype(np.float32)),
    )
    val_x = torch.from_numpy(X_train[val_idx]).to(device)
    val_y = torch.from_numpy(y_train[val_idx].astype(np.float32)).to(device)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True
    )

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

    for _ in range(1, config.epochs + 1):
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


def build_keras_model(input_dim: int, config: PipelineConfig) -> Any:
    """Build a Keras Sequential binary classifier for tabular features."""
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
    """Train a TensorFlow/Keras classifier if TensorFlow is available."""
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
