"""
Layer 2 – Advanced PE Feature XGBoost Model.

Features used:
  file_size, byte_entropy, byte_histogram_mean, max_section_entropy,
  text_section_entropy, entry_point_section_entropy, number_of_sections,
  section_size_std, number_of_imported_dlls, number_of_imported_functions,
  import_function_ratio, uses_VirtualAlloc, uses_CreateRemoteThread,
  uses_WriteProcessMemory, uses_GetProcAddress, url_count,
  ip_address_count, powershell_or_cmd_string_flag, wx_section_count,
  suspicious_section_name_flag

Additionally receives ``layer1_proba`` (the malware probability from
Layer 1) as a stacking feature.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from behavior_model.config import LAYER2_PARAMS, LAYER2_FEATURES


class Layer2Model:
    """XGBoost classifier for advanced PE-level behaviour features."""

    STACKING_COL = "layer1_proba"

    def __init__(self, params: dict | None = None):
        self.params = params or LAYER2_PARAMS
        self.model = XGBClassifier(**self.params)
        self.feature_names = LAYER2_FEATURES + [self.STACKING_COL]

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _add_stacking_feature(
        X: pd.DataFrame, layer1_proba: np.ndarray
    ) -> pd.DataFrame:
        """Append the Layer-1 malware probability as a new column."""
        X = X.copy()
        X["layer1_proba"] = layer1_proba
        return X

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        layer1_proba_train: np.ndarray,
        **kwargs,
    ):
        """Train the Layer 2 model with stacking features from Layer 1."""
        print("[Layer2] Training XGBoost …")
        X_combined = self._add_stacking_feature(X_train, layer1_proba_train)
        self.model.fit(X_combined[self.feature_names], y_train, **kwargs)
        print("[Layer2] Training complete.")
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(
        self, X: pd.DataFrame, layer1_proba: np.ndarray
    ) -> np.ndarray:
        """Return binary predictions (0 / 1)."""
        X_combined = self._add_stacking_feature(X, layer1_proba)
        return self.model.predict(X_combined[self.feature_names])

    def predict_proba(
        self, X: pd.DataFrame, layer1_proba: np.ndarray
    ) -> np.ndarray:
        """Return probability estimates [P(benign), P(malware)]."""
        X_combined = self._add_stacking_feature(X, layer1_proba)
        return self.model.predict_proba(X_combined[self.feature_names])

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
        print(f"[Layer2] Model saved -> {path}")

    def load(self, path: str):
        """Load a previously saved XGBoost model."""
        self.model.load_model(path)
        print(f"[Layer2] Model loaded <- {path}")
        return self
