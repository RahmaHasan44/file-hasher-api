"""
XGBoost Model for Antivirus Detection
======================================
Implements the 2-layer XGBoost architecture:
  - Layer 1 (Static): Uses PE structural features
  - Layer 2 (Advanced): Uses behavioral/suspicious indicators
  - Ensemble: Combines both layers for final prediction
"""

import os
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class AntivirusXGBoostLayer:
    """
    A single XGBoost layer (Static or Advanced).
    """

    def __init__(
        self,
        layer_name: str,
        scale_pos_weight: float = 1.0,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int = 3,
        gamma: float = 0.1,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
    ):
        self.layer_name = layer_name
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            gamma=gamma,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_trained = False

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        early_stopping_rounds: int = 20,
    ) -> None:
        """Train the XGBoost model with optional early stopping."""
        print(f"\n{'='*60}")
        print(f"Training {self.layer_name} Layer")
        print(f"{'='*60}")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Features: {X_train.shape[1]}")

        fit_params: Dict[str, Any] = {}

        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["verbose"] = 50

        self.model.fit(X_train, y_train, **fit_params)
        self.is_trained = True
        print(f"  {self.layer_name} Layer training complete!")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get binary predictions."""
        if not self.is_trained:
            raise RuntimeError(f"{self.layer_name} layer has not been trained yet")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions (probability of being malware)."""
        if not self.is_trained:
            raise RuntimeError(f"{self.layer_name} layer has not been trained yet")
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate the model and return metrics."""
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)

        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "f1_score": f1_score(y, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y, y_proba),
        }

        print(f"\n--- {self.layer_name} Layer Evaluation ---")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")

        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(y, y_pred)
        print(f"  TN={cm[0][0]}  FP={cm[0][1]}")
        print(f"  FN={cm[1][0]}  TP={cm[1][1]}")

        print(f"\nClassification Report:")
        print(classification_report(y, y_pred, target_names=["Clean", "Malware"]))

        return metrics

    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance scores."""
        if not self.is_trained:
            raise RuntimeError(f"{self.layer_name} layer has not been trained yet")
        return self.model.feature_importances_

    def save(self, filepath: str) -> None:
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"  {self.layer_name} model saved to: {filepath}")

    def load(self, filepath: str) -> None:
        """Load a trained model from disk."""
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"  {self.layer_name} model loaded from: {filepath}")


class TwoLayerAntivirusModel:
    """
    2-Layer Ensemble Antivirus Model
    =================================
    Layer 1 (Static): Analyzes PE file structure
    Layer 2 (Advanced): Analyzes behavioral indicators

    Ensemble Strategy:
    - Weighted average of probabilities from both layers
    - Static layer acts as first-pass filter
    - Advanced layer provides deeper behavioral analysis
    - Final decision uses configurable threshold
    """

    def __init__(
        self,
        scale_pos_weight: float = 1.0,
        static_weight: float = 0.4,
        advanced_weight: float = 0.6,
        threshold: float = 0.5,
        **xgb_params,
    ):
        self.static_weight = static_weight
        self.advanced_weight = advanced_weight
        self.threshold = threshold

        self.static_layer = AntivirusXGBoostLayer(
            layer_name="Static",
            scale_pos_weight=scale_pos_weight,
            **xgb_params,
        )
        self.advanced_layer = AntivirusXGBoostLayer(
            layer_name="Advanced",
            scale_pos_weight=scale_pos_weight,
            **xgb_params,
        )

    def train(
        self,
        X_train_static: np.ndarray,
        X_train_advanced: np.ndarray,
        y_train: np.ndarray,
        X_val_static: Optional[np.ndarray] = None,
        X_val_advanced: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> None:
        """Train both layers."""
        print("\n" + "=" * 60)
        print("Training 2-Layer Antivirus Model")
        print("=" * 60)

        self.static_layer.train(X_train_static, y_train, X_val_static, y_val)
        self.advanced_layer.train(X_train_advanced, y_train, X_val_advanced, y_val)

        print("\nBoth layers trained successfully!")

    def predict_proba(
        self,
        X_static: np.ndarray,
        X_advanced: np.ndarray,
    ) -> np.ndarray:
        """
        Get ensemble probability predictions.
        Combines static and advanced layer predictions using weighted average.
        """
        static_proba = self.static_layer.predict_proba(X_static)
        advanced_proba = self.advanced_layer.predict_proba(X_advanced)

        # Weighted ensemble
        ensemble_proba = (
            self.static_weight * static_proba
            + self.advanced_weight * advanced_proba
        )
        return ensemble_proba

    def predict(
        self,
        X_static: np.ndarray,
        X_advanced: np.ndarray,
    ) -> np.ndarray:
        """Get binary predictions using the ensemble threshold."""
        proba = self.predict_proba(X_static, X_advanced)
        return (proba >= self.threshold).astype(int)

    def evaluate(
        self,
        X_static: np.ndarray,
        X_advanced: np.ndarray,
        y: np.ndarray,
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all layers and the ensemble.

        Returns:
            Dict with keys 'static', 'advanced', 'ensemble' each containing metrics
        """
        results = {}

        # Evaluate individual layers
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)

        results["static"] = self.static_layer.evaluate(X_static, y)
        results["advanced"] = self.advanced_layer.evaluate(X_advanced, y)

        # Evaluate ensemble
        y_pred = self.predict(X_static, X_advanced)
        y_proba = self.predict_proba(X_static, X_advanced)

        ensemble_metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "f1_score": f1_score(y, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y, y_proba),
        }

        print(f"\n--- Ensemble (Combined) Evaluation ---")
        print(f"  Weights: Static={self.static_weight}, Advanced={self.advanced_weight}")
        print(f"  Threshold: {self.threshold}")
        for name, value in ensemble_metrics.items():
            print(f"  {name}: {value:.4f}")

        cm = confusion_matrix(y, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"  TN={cm[0][0]}  FP={cm[0][1]}")
        print(f"  FN={cm[1][0]}  TP={cm[1][1]}")

        print(f"\nClassification Report:")
        print(classification_report(y, y_pred, target_names=["Clean", "Malware"]))

        results["ensemble"] = ensemble_metrics

        return results

    def save(self, output_dir: str) -> None:
        """Save both trained models to disk."""
        os.makedirs(output_dir, exist_ok=True)
        self.static_layer.save(os.path.join(output_dir, "static_layer.joblib"))
        self.advanced_layer.save(os.path.join(output_dir, "advanced_layer.joblib"))

        # Save ensemble config
        config = {
            "static_weight": self.static_weight,
            "advanced_weight": self.advanced_weight,
            "threshold": self.threshold,
        }
        config_path = os.path.join(output_dir, "ensemble_config.joblib")
        joblib.dump(config, config_path)
        print(f"  Ensemble config saved to: {config_path}")

    def load(self, model_dir: str) -> None:
        """Load trained models from disk."""
        self.static_layer.load(os.path.join(model_dir, "static_layer.joblib"))
        self.advanced_layer.load(os.path.join(model_dir, "advanced_layer.joblib"))

        config_path = os.path.join(model_dir, "ensemble_config.joblib")
        if os.path.exists(config_path):
            config = joblib.load(config_path)
            self.static_weight = config["static_weight"]
            self.advanced_weight = config["advanced_weight"]
            self.threshold = config["threshold"]
            print(f"  Ensemble config loaded from: {config_path}")
