"""
Data Utilities
==============
Functions for loading, preprocessing, and splitting data for the XGBoost antivirus model.
Handles both CSV input and PE-extracted feature dictionaries.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from antivirus_model import ALL_FEATURES, ADVANCED_FEATURES, STATIC_FEATURES


def load_csv_data(csv_path: str) -> pd.DataFrame:
    """
    Load feature data from a CSV file.

    The CSV must contain columns matching the 20 feature names
    plus a 'label' column (1 = malware, 0 = clean).

    Args:
        csv_path: Path to the CSV file

    Returns:
        DataFrame with features and labels
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Validate required columns
    missing = [f for f in ALL_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required feature columns: {missing}\n"
            f"Expected columns: {ALL_FEATURES + ['label']}"
        )

    if "label" not in df.columns:
        raise ValueError("CSV is missing required 'label' column")

    print(f"[INFO] Loaded {len(df)} samples from {csv_path}")
    print(f"  Malware: {(df['label'] == 1).sum()}, Clean: {(df['label'] == 0).sum()}")

    return df


def features_dicts_to_dataframe(feature_dicts: List[Dict[str, float]]) -> pd.DataFrame:
    """
    Convert a list of feature dictionaries (from PE extraction) to a DataFrame.

    Args:
        feature_dicts: List of dicts from pe_extractor

    Returns:
        DataFrame with features and labels
    """
    df = pd.DataFrame(feature_dicts)
    print(f"[INFO] Created DataFrame with {len(df)} samples")
    if "label" in df.columns:
        print(f"  Malware: {(df['label'] == 1).sum()}, Clean: {(df['label'] == 0).sum()}")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the feature DataFrame:
    - Handle missing values (fill with 0)
    - Remove duplicates
    - Ensure correct data types

    Args:
        df: Raw feature DataFrame

    Returns:
        Preprocessed DataFrame
    """
    initial_len = len(df)

    # Fill missing values with 0
    feature_cols = [c for c in ALL_FEATURES if c in df.columns]
    df[feature_cols] = df[feature_cols].fillna(0)

    # Remove exact duplicates (based on features only)
    df = df.drop_duplicates(subset=feature_cols, keep="first")

    # Ensure numeric types
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    removed = initial_len - len(df)
    if removed > 0:
        print(f"[INFO] Removed {removed} duplicate samples")
    print(f"[INFO] Preprocessed data: {len(df)} samples remaining")

    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets with stratified sampling.

    Args:
        df: Preprocessed DataFrame
        test_size: Fraction for test set (default 0.2)
        random_state: Random seed for reproducibility

    Returns:
        (train_df, test_df)
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    print(f"[INFO] Split data: {len(train_df)} train, {len(test_df)} test")
    print(f"  Train - Malware: {(train_df['label'] == 1).sum()}, "
          f"Clean: {(train_df['label'] == 0).sum()}")
    print(f"  Test  - Malware: {(test_df['label'] == 1).sum()}, "
          f"Clean: {(test_df['label'] == 0).sum()}")

    return train_df, test_df


def get_feature_arrays(
    df: pd.DataFrame,
    feature_set: str = "all",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract feature matrix (X) and label vector (y) from DataFrame.

    Args:
        df: DataFrame with features and labels
        feature_set: Which features to extract:
            - "all": All 20 features
            - "static": Only static features (1-11)
            - "advanced": Only advanced features (12-20)

    Returns:
        (X, y) as numpy arrays
    """
    if feature_set == "static":
        features = STATIC_FEATURES
    elif feature_set == "advanced":
        features = ADVANCED_FEATURES
    elif feature_set == "all":
        features = ALL_FEATURES
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}. Use 'all', 'static', or 'advanced'.")

    X = df[features].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)

    return X, y


def calculate_scale_pos_weight(y: np.ndarray) -> float:
    """
    Calculate scale_pos_weight for handling class imbalance in XGBoost.
    Formula: count(negative) / count(positive)

    With 14k malware (positive=1) and 7k clean (negative=0):
    scale_pos_weight = 7000 / 14000 = 0.5

    Args:
        y: Label array

    Returns:
        scale_pos_weight value
    """
    n_positive = np.sum(y == 1)
    n_negative = np.sum(y == 0)

    if n_positive == 0:
        return 1.0

    weight = n_negative / n_positive
    print(f"[INFO] Class balance - Positive: {n_positive}, Negative: {n_negative}")
    print(f"  scale_pos_weight: {weight:.4f}")
    return weight
