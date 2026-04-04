"""
Layer 1 – Basic File Feature XGBoost Model.

Features used:
  file_size, entropy, size_log, is_high_entropy, is_low_entropy,
  is_small_file, is_large_file, size_vs_mean, entropy_x_size,
  entropy_category
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from behavior_model.config import LAYER1_PARAMS, LAYER1_FEATURES


class Layer1Model:
    """XGBoost classifier for basic file-level behaviour features."""

    def __init__(self, params: dict | None = None):
        self.params = params or LAYER1_PARAMS
        self.model = XGBClassifier(**self.params)
        self.feature_names = LAYER1_FEATURES

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs):
        """Train the Layer 1 model."""
        print("[Layer1] Training XGBoost …")
        self.model.fit(X_train[self.feature_names], y_train, **kwargs)
        print("[Layer1] Training complete.")
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return binary predictions (0 / 1)."""
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability estimates [P(benign), P(malware)]."""
        return self.model.predict_proba(X[self.feature_names])

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------
    def get_feature_importance(self) -> pd.DataFrame:
        """Return a DataFrame of feature importances sorted descending."""
        importance = self.model.feature_importances_
        df = pd.DataFrame(
            {"feature": self.feature_names, "importance": importance}
        )
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str):
        """Save the underlying XGBoost model to a JSON file."""
        self.model.save_model(path)
        print(f"[Layer1] Model saved -> {path}")

    def load(self, path: str):
        """Load a previously saved XGBoost model."""
        self.model.load_model(path)
        print(f"[Layer1] Model loaded <- {path}")
        return self
