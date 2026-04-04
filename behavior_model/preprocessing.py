"""
Data preprocessing utilities for the Behavior Model.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from behavior_model.config import (
    LAYER1_FEATURES,
    LAYER2_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
)


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV file and return a DataFrame."""
    df = pd.read_csv(path)
    print(f"[INFO] Loaded {path}  ->  {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def validate_columns(df: pd.DataFrame, required_columns: list, dataset_name: str):
    """Check that all required columns exist in the DataFrame."""
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"[{dataset_name}] Missing columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def encode_categorical(df: pd.DataFrame, columns: list) -> tuple:
    """
    Label-encode any categorical (object / string) columns.
    Returns (transformed_df, dict_of_encoders).
    """
    encoders = {}
    df = df.copy()
    for col in columns:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def handle_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """Fill missing numeric values with the chosen strategy."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if strategy == "median":
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    elif strategy == "mean":
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    elif strategy == "zero":
        df[numeric_cols] = df[numeric_cols].fillna(0)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return df


def prepare_layer1_data(df: pd.DataFrame):
    """
    Prepare Layer 1 data: validate, encode, handle missing, split.
    Returns (X_train, X_test, y_train, y_test, encoders).
    """
    validate_columns(df, LAYER1_FEATURES + [TARGET_COLUMN], "Layer1")

    df, encoders = encode_categorical(df, LAYER1_FEATURES)
    df = handle_missing_values(df)

    X = df[LAYER1_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[Layer1] Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, encoders


def prepare_layer2_data(df: pd.DataFrame):
    """
    Prepare Layer 2 data: validate, encode, handle missing, split.
    Returns (X_train, X_test, y_train, y_test, encoders).
    """
    validate_columns(df, LAYER2_FEATURES + [TARGET_COLUMN], "Layer2")

    df, encoders = encode_categorical(df, LAYER2_FEATURES)
    df = handle_missing_values(df)

    X = df[LAYER2_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[Layer2] Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, encoders
