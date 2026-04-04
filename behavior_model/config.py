"""
Configuration for the 2-Layer XGBoost Behavior Model.
"""

import os

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------

LAYER1_FEATURES = [
    "file_size",
    "entropy",
    "size_log",
    "is_high_entropy",
    "is_low_entropy",
    "is_small_file",
    "is_large_file",
    "size_vs_mean",
    "entropy_x_size",
    "entropy_category",
]

LAYER2_FEATURES = [
    "file_size",
    "byte_entropy",
    "byte_histogram_mean",
    "max_section_entropy",
    "text_section_entropy",
    "entry_point_section_entropy",
    "number_of_sections",
    "section_size_std",
    "number_of_imported_dlls",
    "number_of_imported_functions",
    "import_function_ratio",
    "uses_VirtualAlloc",
    "uses_CreateRemoteThread",
    "uses_WriteProcessMemory",
    "uses_GetProcAddress",
    "url_count",
    "ip_address_count",
    "powershell_or_cmd_string_flag",
    "wx_section_count",
    "suspicious_section_name_flag",
]

# The target column name (label) – adjust if your CSV uses a different name
TARGET_COLUMN = "label"

# ---------------------------------------------------------------------------
# Default data paths (Windows – update if running on a different OS)
# ---------------------------------------------------------------------------

DEFAULT_LAYER1_DATA_PATH = os.path.join(
    "data", "processed", "full_dataset.csv"
)
DEFAULT_LAYER2_DATA_PATH = os.path.join(
    "data", "processed", "advanced_features.csv"
)

# ---------------------------------------------------------------------------
# Default XGBoost hyper-parameters
# ---------------------------------------------------------------------------

LAYER1_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
}

LAYER2_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma": 0.2,
    "reg_alpha": 0.1,
    "reg_lambda": 1.5,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
}

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

TEST_SIZE = 0.2
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------

MODEL_OUTPUT_DIR = os.path.join("models", "behavior")
REPORT_OUTPUT_DIR = os.path.join("reports", "behavior")
