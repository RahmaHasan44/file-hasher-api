# XGBoost Antivirus Model - 2-Layer Architecture

## Overview

This is an AI-based antivirus behavioral analysis model using XGBoost with a **2-layer architecture**:

- **Layer 1 (Static)**: Analyzes PE file structural features (size, entropy, sections, imports)
- **Layer 2 (Advanced)**: Analyzes behavioral indicators (suspicious APIs, network indicators, obfuscation)

Both layers are combined using a **weighted ensemble** for the final prediction.

## Features (20 Total)

### Static Features (Layer 1) - Features 1-11
| # | Feature | Description |
|---|---------|-------------|
| 1 | `file_size` | Size of the PE file in bytes |
| 2 | `byte_entropy` | Shannon entropy of the entire file |
| 3 | `byte_histogram_mean` | Mean of the byte frequency distribution |
| 4 | `max_section_entropy` | Highest entropy among all PE sections |
| 5 | `text_section_entropy` | Entropy of the .text section |
| 6 | `entry_point_section_entropy` | Entropy of the section containing the entry point |
| 7 | `number_of_sections` | Total number of PE sections |
| 8 | `section_size_std` | Standard deviation of section sizes |
| 9 | `number_of_imported_dlls` | Count of imported DLLs |
| 10 | `number_of_imported_functions` | Count of imported functions |
| 11 | `import_function_ratio` | Ratio of functions to DLLs |

### Advanced Features (Layer 2) - Features 12-20
| # | Feature | Description |
|---|---------|-------------|
| 12 | `uses_VirtualAlloc` | Flag: uses VirtualAlloc API (memory injection) |
| 13 | `uses_CreateRemoteThread` | Flag: uses CreateRemoteThread (code injection) |
| 14 | `uses_WriteProcessMemory` | Flag: uses WriteProcessMemory (process hollowing) |
| 15 | `uses_GetProcAddress` | Flag: uses GetProcAddress (dynamic API resolution) |
| 16 | `url_count` | Count of URLs found in file strings |
| 17 | `ip_address_count` | Count of IP addresses found in file strings |
| 18 | `powershell_or_cmd_string_flag` | Flag: contains PowerShell/CMD strings |
| 19 | `wx_section_count` | Sections with both Write + Execute permissions |
| 20 | `suspicious_section_name_flag` | Flag: has packer section names (UPX, ASPack, etc.) |

## Dataset

- **14,000 malware samples** (label = 1)
- **7,000 clean/benign samples** (label = 0)
- Class imbalance handled via `scale_pos_weight` in XGBoost

## Installation

```bash
pip install -r antivirus_model/requirements.txt
```

## Usage

### 1. Generate Synthetic Data & Train
```bash
python -m antivirus_model.train --generate-synthetic --output-dir output
```

### 2. Train from CSV (Pre-extracted Features)
```bash
python -m antivirus_model.train --csv path/to/features.csv --output-dir output
```

### 3. Train from PE Files
```bash
python -m antivirus_model.train --malware-dir /path/to/malware --clean-dir /path/to/clean --output-dir output
```

### 4. Predict a Single PE File
```bash
python -m antivirus_model.predict --file /path/to/suspicious.exe --model-dir output/models
```

### 5. Batch Predict from CSV
```bash
python -m antivirus_model.predict --csv /path/to/features.csv --model-dir output/models --output-csv predictions.csv
```

## Project Structure
```
antivirus_model/
├── __init__.py                    # Feature definitions & constants
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── train.py                       # Training pipeline
├── predict.py                     # Prediction pipeline
├── generate_synthetic_data.py     # Synthetic data generator
├── feature_extraction/
│   ├── __init__.py
│   └── pe_extractor.py            # PE file feature extraction
├── models/
│   ├── __init__.py
│   └── xgboost_model.py           # XGBoost model classes
├── utils/
│   ├── __init__.py
│   ├── data_utils.py              # Data loading & preprocessing
│   └── visualization.py           # Plotting & visualization
└── data/
    └── (generated datasets)
```

## Output
After training, the `output/` directory contains:
```
output/
├── models/
│   ├── static_layer.joblib        # Trained static layer model
│   ├── advanced_layer.joblib      # Trained advanced layer model
│   └── ensemble_config.joblib     # Ensemble weights & threshold
└── plots/
    ├── static_feature_importance.png
    ├── advanced_feature_importance.png
    ├── static_confusion_matrix.png
    ├── advanced_confusion_matrix.png
    ├── ensemble_confusion_matrix.png
    ├── roc_curves_comparison.png
    └── metrics_comparison.png
```

## Architecture Details

### Ensemble Strategy
- Static Layer weight: **0.4**
- Advanced Layer weight: **0.6** (behavioral analysis is more indicative)
- Decision threshold: **0.5**
- Final score = `0.4 * static_score + 0.6 * advanced_score`

### XGBoost Hyperparameters
- `n_estimators`: 300
- `max_depth`: 6
- `learning_rate`: 0.1
- `subsample`: 0.8
- `colsample_bytree`: 0.8
- `scale_pos_weight`: auto-calculated from class distribution
