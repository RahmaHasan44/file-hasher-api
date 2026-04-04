"""
Prediction / inference script for the 2-Layer XGBoost Behavior Model.

Usage
-----
    python -m behavior_model.predict \
        --layer1-data  sample_layer1.csv \
        --layer2-data  sample_layer2.csv \
        --model-dir    models/behavior \
        --output       predictions.csv
"""

import argparse
import os

import pandas as pd

from behavior_model.config import MODEL_OUTPUT_DIR
from behavior_model.preprocessing import (
    load_csv,
    encode_categorical,
    handle_missing_values,
)
from behavior_model.config import LAYER1_FEATURES, LAYER2_FEATURES
from behavior_model.pipeline import BehaviorPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with the trained 2-Layer Behavior Model"
    )
    parser.add_argument(
        "--layer1-data", type=str, required=True,
        help="Path to CSV with Layer 1 features",
    )
    parser.add_argument(
        "--layer2-data", type=str, required=True,
        help="Path to CSV with Layer 2 features",
    )
    parser.add_argument(
        "--model-dir", type=str, default=MODEL_OUTPUT_DIR,
        help="Directory containing saved models",
    )
    parser.add_argument(
        "--output", type=str, default="predictions.csv",
        help="Path to save predictions CSV",
    )
    args = parser.parse_args()

    # Load models
    pipeline = BehaviorPipeline()
    pipeline.load_models(args.model_dir)

    # Load & preprocess data
    df1 = load_csv(args.layer1_data)
    df2 = load_csv(args.layer2_data)

    df1, _ = encode_categorical(df1, LAYER1_FEATURES)
    df1 = handle_missing_values(df1)

    df2, _ = encode_categorical(df2, LAYER2_FEATURES)
    df2 = handle_missing_values(df2)

    # Predict
    predictions = pipeline.predict(df1[LAYER1_FEATURES], df2[LAYER2_FEATURES])
    probabilities = pipeline.predict_proba(df1[LAYER1_FEATURES], df2[LAYER2_FEATURES])

    # Build output
    result = pd.DataFrame({
        "prediction": predictions,
        "malware_probability": probabilities[:, 1],
        "benign_probability": probabilities[:, 0],
    })
    result.to_csv(args.output, index=False)
    print(f"\n[DONE] Predictions saved -> {args.output}")
    print(f"  Total samples  : {len(result)}")
    print(f"  Predicted malware: {(predictions == 1).sum()}")
    print(f"  Predicted benign : {(predictions == 0).sum()}")


if __name__ == "__main__":
    main()
