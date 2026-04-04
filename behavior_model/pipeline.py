"""
BehaviorPipeline – orchestrates the 2-layer stacking XGBoost model.

Workflow
--------
1. Load & preprocess Layer 1 data  (full_dataset.csv)
2. Train Layer 1 XGBoost on basic features
3. Generate Layer 1 probabilities (out-of-fold for train, direct for test)
4. Load & preprocess Layer 2 data  (advanced_features.csv)
5. Merge Layer 1 probabilities as a stacking feature into Layer 2
6. Train Layer 2 XGBoost on advanced features + Layer 1 proba
7. Evaluate both layers and the final output
"""

import os
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from behavior_model.config import (
    MODEL_OUTPUT_DIR,
    REPORT_OUTPUT_DIR,
    TARGET_COLUMN,
    LAYER1_FEATURES,
    LAYER2_FEATURES,
)
from behavior_model.preprocessing import (
    load_csv,
    prepare_layer1_data,
    prepare_layer2_data,
)
from behavior_model.layer1_model import Layer1Model
from behavior_model.layer2_model import Layer2Model
from behavior_model.evaluate import (
    compute_metrics,
    print_metrics,
    print_classification_report,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
)


class BehaviorPipeline:
    """End-to-end 2-layer stacking pipeline."""

    def __init__(self, layer1_params=None, layer2_params=None):
        self.layer1 = Layer1Model(params=layer1_params)
        self.layer2 = Layer2Model(params=layer2_params)

        # filled after training
        self.layer1_metrics = {}
        self.layer2_metrics = {}
        self.final_metrics = {}

    # ==================================================================
    # Training
    # ==================================================================
    def train(
        self,
        layer1_csv_path: str,
        layer2_csv_path: str,
        save_models: bool = True,
        save_reports: bool = True,
    ):
        """Run the full training pipeline."""

        # ---- Layer 1 ------------------------------------------------
        print("\n" + "=" * 60)
        print("  LAYER 1 – Basic File Features")
        print("=" * 60)
        df1 = load_csv(layer1_csv_path)
        X1_train, X1_test, y1_train, y1_test, enc1 = prepare_layer1_data(df1)

        self.layer1.fit(X1_train, y1_train)

        # Out-of-fold predictions for the *training* set (avoid data leakage)
        l1_train_proba = cross_val_predict(
            self.layer1.model,
            X1_train[LAYER1_FEATURES],
            y1_train,
            cv=5,
            method="predict_proba",
        )[:, 1]

        l1_test_proba = self.layer1.predict_proba(X1_test)[:, 1]
        l1_test_pred = self.layer1.predict(X1_test)

        self.layer1_metrics = compute_metrics(y1_test, l1_test_pred, l1_test_proba)
        print_metrics(self.layer1_metrics, "Layer 1 – Test Metrics")
        print_classification_report(y1_test, l1_test_pred, "Layer 1 Classification Report")

        # ---- Layer 2 ------------------------------------------------
        print("\n" + "=" * 60)
        print("  LAYER 2 – Advanced PE Features + Stacking")
        print("=" * 60)
        df2 = load_csv(layer2_csv_path)
        X2_train, X2_test, y2_train, y2_test, enc2 = prepare_layer2_data(df2)

        # We need to align Layer 1 proba with Layer 2's rows.
        # If both datasets share the same row ordering / index,
        # we map via the original indices.  Otherwise, we re-predict
        # from Layer 1 on the Layer 2 features that overlap (file_size).
        l1_proba_for_l2_train = self._align_layer1_proba(
            df1, X2_train, l1_train_proba, X1_train, phase="train"
        )
        l1_proba_for_l2_test = self._align_layer1_proba(
            df1, X2_test, l1_test_proba, X1_test, phase="test"
        )

        self.layer2.fit(X2_train, y2_train, l1_proba_for_l2_train)

        l2_test_pred = self.layer2.predict(X2_test, l1_proba_for_l2_test)
        l2_test_proba = self.layer2.predict_proba(X2_test, l1_proba_for_l2_test)[:, 1]

        self.layer2_metrics = compute_metrics(y2_test, l2_test_pred, l2_test_proba)
        self.final_metrics = self.layer2_metrics  # final output comes from Layer 2
        print_metrics(self.layer2_metrics, "Layer 2 (Final) – Test Metrics")
        print_classification_report(y2_test, l2_test_pred, "Layer 2 Classification Report")

        # ---- Persistence & reports -----------------------------------
        if save_models:
            self._save_models()
        if save_reports:
            self._save_reports(
                y1_test, l1_test_pred, l1_test_proba,
                y2_test, l2_test_pred, l2_test_proba,
            )

        print("\n[DONE] Pipeline training finished.")
        return self

    # ==================================================================
    # Prediction (inference)
    # ==================================================================
    def predict(self, layer1_df: pd.DataFrame, layer2_df: pd.DataFrame) -> np.ndarray:
        """Run prediction through both layers and return final labels."""
        l1_proba = self.layer1.predict_proba(layer1_df)[:, 1]
        return self.layer2.predict(layer2_df, l1_proba)

    def predict_proba(self, layer1_df: pd.DataFrame, layer2_df: pd.DataFrame) -> np.ndarray:
        """Run prediction and return final probability estimates."""
        l1_proba = self.layer1.predict_proba(layer1_df)[:, 1]
        return self.layer2.predict_proba(layer2_df, l1_proba)

    # ==================================================================
    # Model loading
    # ==================================================================
    def load_models(self, model_dir: str | None = None):
        """Load both layer models from disk."""
        model_dir = model_dir or MODEL_OUTPUT_DIR
        self.layer1.load(os.path.join(model_dir, "layer1_xgboost.json"))
        self.layer2.load(os.path.join(model_dir, "layer2_xgboost.json"))
        return self

    # ==================================================================
    # Internal helpers
    # ==================================================================
    def _align_layer1_proba(
        self,
        df1_full: pd.DataFrame,
        X2_subset: pd.DataFrame,
        l1_proba: np.ndarray,
        X1_subset: pd.DataFrame,
        phase: str,
    ) -> np.ndarray:
        """
        Align Layer 1 probability predictions with Layer 2 rows.

        If both datasets share the same pandas index we match directly.
        Otherwise, we fall back to re-running Layer 1 inference on
        whatever basic features are available in the Layer 2 dataset.
        """
        # Try index-based alignment
        common = X2_subset.index.intersection(X1_subset.index)
        if len(common) == len(X2_subset):
            # Perfect match – reindex
            idx_map = pd.Series(l1_proba, index=X1_subset.index)
            return idx_map.loc[X2_subset.index].values

        # Fallback: re-predict using Layer 1 on columns available in X2
        print(f"  [align-{phase}] Index mismatch – re-predicting Layer 1 on Layer 2 rows")
        available = [c for c in LAYER1_FEATURES if c in X2_subset.columns]
        if not available:
            print(f"  [align-{phase}] WARNING: no Layer 1 features in Layer 2 data – using zeros")
            return np.zeros(len(X2_subset))

        # Build a mini-dataframe with available features, fill missing with 0
        mini = pd.DataFrame(index=X2_subset.index)
        for col in LAYER1_FEATURES:
            if col in X2_subset.columns:
                mini[col] = X2_subset[col]
            else:
                mini[col] = 0
        return self.layer1.predict_proba(mini)[:, 1]

    def _save_models(self):
        os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
        self.layer1.save(os.path.join(MODEL_OUTPUT_DIR, "layer1_xgboost.json"))
        self.layer2.save(os.path.join(MODEL_OUTPUT_DIR, "layer2_xgboost.json"))

        # Save metrics
        metrics_path = os.path.join(MODEL_OUTPUT_DIR, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(
                {
                    "layer1": self.layer1_metrics,
                    "layer2_final": self.layer2_metrics,
                },
                f,
                indent=2,
            )
        print(f"[SAVE] Metrics -> {metrics_path}")

    def _save_reports(
        self,
        y1_true, y1_pred, y1_proba,
        y2_true, y2_pred, y2_proba,
    ):
        os.makedirs(REPORT_OUTPUT_DIR, exist_ok=True)

        plot_confusion_matrix(
            y1_true, y1_pred,
            title="Layer 1 – Confusion Matrix",
            save_path=os.path.join(REPORT_OUTPUT_DIR, "layer1_confusion_matrix.png"),
        )
        plot_roc_curve(
            y1_true, y1_proba,
            title="Layer 1 – ROC Curve",
            save_path=os.path.join(REPORT_OUTPUT_DIR, "layer1_roc_curve.png"),
        )
        plot_feature_importance(
            self.layer1.get_feature_importance(),
            title="Layer 1 – Feature Importance",
            save_path=os.path.join(REPORT_OUTPUT_DIR, "layer1_feature_importance.png"),
        )
        plot_confusion_matrix(
            y2_true, y2_pred,
            title="Layer 2 (Final) – Confusion Matrix",
            save_path=os.path.join(REPORT_OUTPUT_DIR, "layer2_confusion_matrix.png"),
        )
        plot_roc_curve(
            y2_true, y2_proba,
            title="Layer 2 (Final) – ROC Curve",
            save_path=os.path.join(REPORT_OUTPUT_DIR, "layer2_roc_curve.png"),
        )
        plot_feature_importance(
            self.layer2.get_feature_importance(),
            title="Layer 2 – Feature Importance",
            save_path=os.path.join(REPORT_OUTPUT_DIR, "layer2_feature_importance.png"),
        )
