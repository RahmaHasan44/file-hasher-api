"""
CLI training script for the 2-Layer XGBoost Behavior Model.

Usage
-----
    python -m behavior_model.train \
        --layer1-data data/processed/full_dataset.csv \
        --layer2-data data/processed/advanced_features.csv
"""

import argparse

from behavior_model.config import DEFAULT_LAYER1_DATA_PATH, DEFAULT_LAYER2_DATA_PATH
from behavior_model.pipeline import BehaviorPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Train the 2-Layer XGBoost Behavior Analysis Model"
    )
    parser.add_argument(
        "--layer1-data",
        type=str,
        default=DEFAULT_LAYER1_DATA_PATH,
        help="Path to Layer 1 CSV (full_dataset.csv)",
    )
    parser.add_argument(
        "--layer2-data",
        type=str,
        default=DEFAULT_LAYER2_DATA_PATH,
        help="Path to Layer 2 CSV (advanced_features.csv)",
    )
    parser.add_argument(
        "--no-save-models",
        action="store_true",
        help="Skip saving trained models",
    )
    parser.add_argument(
        "--no-save-reports",
        action="store_true",
        help="Skip saving evaluation reports/plots",
    )
    args = parser.parse_args()

    pipeline = BehaviorPipeline()
    pipeline.train(
        layer1_csv_path=args.layer1_data,
        layer2_csv_path=args.layer2_data,
        save_models=not args.no_save_models,
        save_reports=not args.no_save_reports,
    )

    print("\n✓ Training complete!")
    print(f"  Layer 1 Accuracy : {pipeline.layer1_metrics['accuracy']:.4f}")
    print(f"  Layer 2 Accuracy : {pipeline.final_metrics['accuracy']:.4f}")
    print(f"  Final F1 Score   : {pipeline.final_metrics['f1']:.4f}")
    print(f"  Final ROC-AUC    : {pipeline.final_metrics.get('roc_auc', 'N/A')}")


if __name__ == "__main__":
    main()
