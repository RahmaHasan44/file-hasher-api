"""
Prediction Pipeline
====================
Load trained models and make predictions on new files or feature data.

Usage:
    # Predict from PE file:
    python -m antivirus_model.predict --file /path/to/suspicious.exe --model-dir output/models

    # Predict from CSV:
    python -m antivirus_model.predict --csv /path/to/features.csv --model-dir output/models
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from antivirus_model import ADVANCED_FEATURES, ALL_FEATURES, STATIC_FEATURES
from antivirus_model.feature_extraction.pe_extractor import extract_features_from_pe
from antivirus_model.models.xgboost_model import TwoLayerAntivirusModel


def load_model(model_dir: str) -> TwoLayerAntivirusModel:
    """Load a trained 2-layer model from disk."""
    model = TwoLayerAntivirusModel()
    model.load(model_dir)
    return model


def predict_pe_file(
    file_path: str,
    model: TwoLayerAntivirusModel,
) -> Dict:
    """
    Predict whether a PE file is malware or clean.

    Args:
        file_path: Path to the PE file
        model: Trained TwoLayerAntivirusModel

    Returns:
        Prediction result dictionary
    """
    print(f"\n[INFO] Analyzing: {file_path}")

    # Extract features
    features = extract_features_from_pe(file_path)
    if features is None:
        return {
            "file": file_path,
            "error": "Failed to extract features (not a valid PE file)",
            "prediction": "UNKNOWN",
        }

    # Prepare feature arrays
    static_values = np.array(
        [[features[f] for f in STATIC_FEATURES]], dtype=np.float32
    )
    advanced_values = np.array(
        [[features[f] for f in ADVANCED_FEATURES]], dtype=np.float32
    )

    # Get predictions from each layer and ensemble
    static_proba = model.static_layer.predict_proba(static_values)[0]
    advanced_proba = model.advanced_layer.predict_proba(advanced_values)[0]
    ensemble_proba = model.predict_proba(static_values, advanced_values)[0]
    ensemble_pred = model.predict(static_values, advanced_values)[0]

    result = {
        "file": file_path,
        "prediction": "MALWARE" if ensemble_pred == 1 else "CLEAN",
        "ensemble_probability": float(ensemble_proba),
        "static_layer_probability": float(static_proba),
        "advanced_layer_probability": float(advanced_proba),
        "features": features,
    }

    # Print result
    print(f"\n{'='*50}")
    print(f"  RESULT: {result['prediction']}")
    print(f"{'='*50}")
    print(f"  Ensemble Confidence: {ensemble_proba:.4f}")
    print(f"  Static Layer Score:  {static_proba:.4f}")
    print(f"  Advanced Layer Score: {advanced_proba:.4f}")

    # Highlight suspicious indicators
    suspicious = []
    if features.get("uses_VirtualAlloc", 0):
        suspicious.append("VirtualAlloc")
    if features.get("uses_CreateRemoteThread", 0):
        suspicious.append("CreateRemoteThread")
    if features.get("uses_WriteProcessMemory", 0):
        suspicious.append("WriteProcessMemory")
    if features.get("wx_section_count", 0) > 0:
        suspicious.append(f"W+X sections: {int(features['wx_section_count'])}")
    if features.get("suspicious_section_name_flag", 0):
        suspicious.append("Suspicious section names (packer)")
    if features.get("powershell_or_cmd_string_flag", 0):
        suspicious.append("PowerShell/CMD strings")
    if features.get("url_count", 0) > 0:
        suspicious.append(f"URLs found: {int(features['url_count'])}")
    if features.get("ip_address_count", 0) > 0:
        suspicious.append(f"IP addresses: {int(features['ip_address_count'])}")

    if suspicious:
        print(f"\n  Suspicious Indicators:")
        for s in suspicious:
            print(f"    - {s}")

    return result


def predict_csv(
    csv_path: str,
    model: TwoLayerAntivirusModel,
) -> pd.DataFrame:
    """
    Predict malware/clean for all samples in a CSV file.

    Args:
        csv_path: Path to CSV with feature columns
        model: Trained TwoLayerAntivirusModel

    Returns:
        DataFrame with predictions added
    """
    df = pd.read_csv(csv_path)

    # Validate columns
    missing = [f for f in ALL_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    X_static = df[STATIC_FEATURES].values.astype(np.float32)
    X_advanced = df[ADVANCED_FEATURES].values.astype(np.float32)

    # Predictions
    df["static_probability"] = model.static_layer.predict_proba(X_static)
    df["advanced_probability"] = model.advanced_layer.predict_proba(X_advanced)
    df["ensemble_probability"] = model.predict_proba(X_static, X_advanced)
    df["prediction"] = model.predict(X_static, X_advanced)
    df["prediction_label"] = df["prediction"].map({0: "CLEAN", 1: "MALWARE"})

    print(f"\n[INFO] Predictions complete for {len(df)} samples")
    print(f"  Predicted Malware: {(df['prediction'] == 1).sum()}")
    print(f"  Predicted Clean: {(df['prediction'] == 0).sum()}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Predict with 2-Layer XGBoost Antivirus Model"
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--file",
        type=str,
        help="Path to PE file to analyze",
    )
    input_group.add_argument(
        "--csv",
        type=str,
        help="Path to CSV file with features to predict",
    )

    parser.add_argument(
        "--model-dir",
        type=str,
        default="output/models",
        help="Directory with trained models (default: output/models)",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        help="Path to save predictions CSV (for --csv mode)",
    )

    args = parser.parse_args()

    # Load model
    model = load_model(args.model_dir)

    if args.file:
        predict_pe_file(args.file, model)
    elif args.csv:
        result_df = predict_csv(args.csv, model)
        if args.output_csv:
            result_df.to_csv(args.output_csv, index=False)
            print(f"[INFO] Predictions saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
