"""
Configuration and Runtime Environment Flags
=========================================
Centralizes pipeline hyperparameters, feature column definitions, random seed
management, and optional ML/DL library availability checks.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from typing import Any, List, Tuple

# Safe Scikit-Learn import
try:
    import sklearn  # noqa: F401

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Safe PyTorch import
try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

# Safe TensorFlow / Keras import
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
try:
    import tensorflow as tf

    TF_AVAILABLE = True
except ImportError:
    tf = None  # type: ignore[assignment]
    TF_AVAILABLE = False


def setup_logger(name: str = "ml_dl_pipeline", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a formatted logger instance."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


logger = setup_logger()


@dataclass
class PipelineConfig:
    """Parameters for dataset generation, preprocessing, training, and evaluation."""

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

    @property
    def feature_cols(self) -> List[str]:
        """Return all input feature column names in pipeline order."""
        return [*self.numeric_cols, *self.categorical_cols]


def set_global_seeds(seed: int) -> None:
    """Fix random number generator seeds across Python, NumPy, PyTorch, and TensorFlow."""
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    if TORCH_AVAILABLE and torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if TF_AVAILABLE and tf is not None:
        tf.random.set_seed(seed)


def get_runtime_flags() -> dict[str, Any]:
    """Return a dictionary of available ML/DL libraries in the current runtime."""
    return {
        "sklearn": SKLEARN_AVAILABLE,
        "torch": TORCH_AVAILABLE,
        "tensorflow": TF_AVAILABLE,
    }
