"""
Training Pipeline
==================
Main training script for the 2-Layer XGBoost Antivirus Model.
Supports both CSV input and PE file directory input.

Usage:
    # Train from CSV file:
    python -m antivirus_model.train --csv antivirus_model/data/synthetic_dataset.csv

    # Train from PE file directories:
    python -m antivirus_model.train --malware-dir /path/to/malware --clean-dir /path/to/clean

    # Generate synthetic data and train:
    python -m antivirus_model.train --generate-synthetic
"""

import argparse
import os
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd

from antivirus_model import ADVANCED_FEATURES, ALL_FEATURES, STATIC_FEATURES
from antivirus_model.feature_extraction.pe_extractor import (
    extract_features_from_directory,
)
from antivirus_model.models.xgboost_model import TwoLayerAntivirusModel
from antivirus_model.utils.data_utils import (
    calculate_scale_pos_weight,
    features_dicts_to_dataframe,
    get_feature_arrays,
    load_csv_data,
    preprocess_data,
    split_data,
)
from antivirus_model.utils.visualization import generate_all_plots


def train_from_csv(csv_path: str, output_dir: str = "output") -> Dict:
    """
    Train the 2-layer model from a CSV file with pre-extracted features.

    Args:
        csv_path: Path to CSV file with features and labels
        output_dir: Directory to save models and plots

    Returns:
        Evaluation results dictionary
    """
    print("\n" + "=" * 60)
    print("LOADING DATA FROM CSV")
    print("=" * 60)

    df = load_csv_data(csv_path)
    return _train_pipeline(df, output_dir)


def train_from_pe_dirs(
    malware_dir: str,
    clean_dir: str,
    output_dir: str = "output",
    save_features_csv: bool = True,
) -> Dict:
    """
    Train the 2-layer model from PE file directories.

    Args:
        malware_dir: Directory containing malware PE files
        clean_dir: Directory containing clean PE files
        output_dir: Directory to save models and plots
        save_features_csv: Whether to save extracted features to CSV

    Returns:
        Evaluation results dictionary
    """
    print("\n" + "=" * 60)
    print("EXTRACTING FEATURES FROM PE FILES")
    print("=" * 60)

    malware_features = extract_features_from_directory(malware_dir, label=1)
    clean_features = extract_features_from_directory(clean_dir, label=0)

    all_features = malware_features + clean_features
    df = features_dicts_to_dataframe(all_features)

    # Optionally save extracted features to CSV for future use
    if save_features_csv:
        csv_path = os.path.join(output_dir, "extracted_features.csv")
        os.makedirs(output_dir, exist_ok=True)
        # Drop 'filename' column before saving
        save_df = df.drop(columns=["filename"], errors="ignore")
        save_df.to_csv(csv_path, index=False)
        print(f"[INFO] Extracted features saved to: {csv_path}")

    return _train_pipeline(df, output_dir)


def _train_pipeline(df: pd.DataFrame, output_dir: str = "output") -> Dict:
    """
    Core training pipeline used by both CSV and PE-based training.

    Args:
        df: DataFrame with all 20 features and labels
        output_dir: Directory to save models and plots

    Returns:
        Evaluation results dictionary
    """
    start_time = time.time()

    # ===== PREPROCESSING =====
    print("\n" + "=" * 60)
    print("PREPROCESSING DATA")
    print("=" * 60)

    df = preprocess_data(df)

    # ===== SPLIT DATA =====
    print("\n" + "=" * 60)
    print("SPLITTING DATA")
    print("=" * 60)

    train_df, test_df = split_data(df, test_size=0.2, random_state=42)

    # ===== PREPARE FEATURE ARRAYS =====
    X_train_static, y_train = get_feature_arrays(train_df, feature_set="static")
    X_train_advanced, _ = get_feature_arrays(train_df, feature_set="advanced")

    X_test_static, y_test = get_feature_arrays(test_df, feature_set="static")
    X_test_advanced, _ = get_feature_arrays(test_df, feature_set="advanced")

    # ===== HANDLE CLASS IMBALANCE =====
    scale_pos_weight = calculate_scale_pos_weight(y_train)

    # ===== CREATE AND TRAIN MODEL =====
    model = TwoLayerAntivirusModel(
        scale_pos_weight=scale_pos_weight,
        static_weight=0.4,
        advanced_weight=0.6,
        threshold=0.5,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
    )

    model.train(
        X_train_static=X_train_static,
        X_train_advanced=X_train_advanced,
        y_train=y_train,
        X_val_static=X_test_static,
        X_val_advanced=X_test_advanced,
        y_val=y_test,
    )

    # ===== EVALUATE =====
    results = model.evaluate(X_test_static, X_test_advanced, y_test)

    # ===== SAVE MODEL =====
    model_dir = os.path.join(output_dir, "models")
    model.save(model_dir)

    # ===== GENERATE PLOTS =====
    plots_dir = os.path.join(output_dir, "plots")
    generate_all_plots(
        model=model,
        X_test_static=X_test_static,
        X_test_advanced=X_test_advanced,
        y_test=y_test,
        static_feature_names=STATIC_FEATURES,
        advanced_feature_names=ADVANCED_FEATURES,
        results=results,
        output_dir=plots_dir,
    )

    # ===== SUMMARY =====
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Time elapsed: {elapsed:.1f} seconds")
    print(f"  Models saved to: {model_dir}")
    print(f"  Plots saved to: {plots_dir}")
    print(f"\n  Final Ensemble Results:")
    for metric, value in results["ensemble"].items():
        print(f"    {metric}: {value:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train 2-Layer XGBoost Antivirus Model"
    )

    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--csv",
        type=str,
        help="Path to CSV file with pre-extracted features",
    )
    input_group.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="Generate synthetic dataset and train",
    )
    input_group.add_argument(
        "--malware-dir",
        type=str,
        help="Directory containing malware PE files",
    )

    # Additional PE directory option
    parser.add_argument(
        "--clean-dir",
        type=str,
        help="Directory containing clean PE files (required with --malware-dir)",
    )

    # Output options
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory to save models and plots (default: output)",
    )

    args = parser.parse_args()

    if args.csv:
        train_from_csv(args.csv, args.output_dir)
    elif args.generate_synthetic:
        from antivirus_model.generate_synthetic_data import generate_dataset

        csv_path = os.path.join("antivirus_model", "data", "synthetic_dataset.csv")
        generate_dataset(output_path=csv_path)
        train_from_csv(csv_path, args.output_dir)
    elif args.malware_dir:
        if not args.clean_dir:
            parser.error("--clean-dir is required when using --malware-dir")
        train_from_pe_dirs(args.malware_dir, args.clean_dir, args.output_dir)


if __name__ == "__main__":
    main()
