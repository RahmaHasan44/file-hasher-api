"""
Synthetic Data Generator
========================
Generates realistic synthetic data for testing and demonstration.
Creates a CSV with 14,000 malware samples and 7,000 clean samples.

This is useful when PE files are not available for feature extraction.
The generated data mimics realistic distributions of the 20 features.
"""

import os

import numpy as np
import pandas as pd

from antivirus_model import ALL_FEATURES


def generate_clean_samples(n: int = 7000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic clean/benign file features.
    Clean files typically have:
    - Normal entropy (5-7)
    - Moderate number of sections (3-8)
    - Standard imports from common DLLs
    - No suspicious API usage
    - No network indicators
    """
    rng = np.random.RandomState(seed)

    data = {
        # Static features
        "file_size": rng.lognormal(mean=12, sigma=1.5, size=n).clip(1000, 50_000_000),
        "byte_entropy": rng.normal(loc=5.5, scale=0.8, size=n).clip(0, 8),
        "byte_histogram_mean": rng.normal(loc=50, scale=20, size=n).clip(0, 256),
        "max_section_entropy": rng.normal(loc=6.0, scale=0.7, size=n).clip(0, 8),
        "text_section_entropy": rng.normal(loc=6.2, scale=0.5, size=n).clip(0, 8),
        "entry_point_section_entropy": rng.normal(loc=6.0, scale=0.6, size=n).clip(0, 8),
        "number_of_sections": rng.choice([3, 4, 5, 6, 7, 8], size=n, p=[0.1, 0.25, 0.3, 0.2, 0.1, 0.05]),
        "section_size_std": rng.exponential(scale=50000, size=n),
        "number_of_imported_dlls": rng.poisson(lam=8, size=n).clip(1, 50),
        "number_of_imported_functions": rng.poisson(lam=80, size=n).clip(5, 500),
        "import_function_ratio": rng.normal(loc=10, scale=3, size=n).clip(1, 50),

        # Advanced features - clean files rarely use suspicious APIs
        "uses_VirtualAlloc": rng.choice([0, 1], size=n, p=[0.85, 0.15]),
        "uses_CreateRemoteThread": rng.choice([0, 1], size=n, p=[0.97, 0.03]),
        "uses_WriteProcessMemory": rng.choice([0, 1], size=n, p=[0.96, 0.04]),
        "uses_GetProcAddress": rng.choice([0, 1], size=n, p=[0.60, 0.40]),
        "url_count": rng.poisson(lam=0.3, size=n),
        "ip_address_count": rng.poisson(lam=0.1, size=n),
        "powershell_or_cmd_string_flag": rng.choice([0, 1], size=n, p=[0.92, 0.08]),
        "wx_section_count": rng.choice([0, 1, 2], size=n, p=[0.85, 0.12, 0.03]),
        "suspicious_section_name_flag": rng.choice([0, 1], size=n, p=[0.95, 0.05]),
    }

    df = pd.DataFrame(data)
    df["label"] = 0
    return df


def generate_malware_samples(n: int = 14000, seed: int = 123) -> pd.DataFrame:
    """
    Generate synthetic malware file features.
    Malware files typically have:
    - Higher entropy (packed/encrypted)
    - Unusual section counts
    - Heavy use of suspicious APIs
    - Network indicators (C2 communication)
    - Packed/obfuscated sections
    """
    rng = np.random.RandomState(seed)

    data = {
        # Static features - malware tends to have higher entropy, unusual structure
        "file_size": rng.lognormal(mean=11, sigma=2.0, size=n).clip(500, 100_000_000),
        "byte_entropy": rng.normal(loc=7.0, scale=0.6, size=n).clip(0, 8),
        "byte_histogram_mean": rng.normal(loc=120, scale=40, size=n).clip(0, 256),
        "max_section_entropy": rng.normal(loc=7.2, scale=0.5, size=n).clip(0, 8),
        "text_section_entropy": rng.normal(loc=6.8, scale=0.7, size=n).clip(0, 8),
        "entry_point_section_entropy": rng.normal(loc=7.0, scale=0.6, size=n).clip(0, 8),
        "number_of_sections": rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], size=n,
                                          p=[0.05, 0.08, 0.15, 0.15, 0.15, 0.12, 0.1, 0.08, 0.07, 0.05]),
        "section_size_std": rng.exponential(scale=100000, size=n),
        "number_of_imported_dlls": rng.poisson(lam=5, size=n).clip(0, 30),
        "number_of_imported_functions": rng.poisson(lam=40, size=n).clip(0, 300),
        "import_function_ratio": rng.normal(loc=8, scale=4, size=n).clip(0, 50),

        # Advanced features - malware heavily uses suspicious APIs
        "uses_VirtualAlloc": rng.choice([0, 1], size=n, p=[0.25, 0.75]),
        "uses_CreateRemoteThread": rng.choice([0, 1], size=n, p=[0.50, 0.50]),
        "uses_WriteProcessMemory": rng.choice([0, 1], size=n, p=[0.45, 0.55]),
        "uses_GetProcAddress": rng.choice([0, 1], size=n, p=[0.15, 0.85]),
        "url_count": rng.poisson(lam=3, size=n),
        "ip_address_count": rng.poisson(lam=2, size=n),
        "powershell_or_cmd_string_flag": rng.choice([0, 1], size=n, p=[0.35, 0.65]),
        "wx_section_count": rng.choice([0, 1, 2, 3], size=n, p=[0.20, 0.35, 0.30, 0.15]),
        "suspicious_section_name_flag": rng.choice([0, 1], size=n, p=[0.40, 0.60]),
    }

    df = pd.DataFrame(data)
    df["label"] = 1
    return df


def generate_dataset(
    n_malware: int = 14000,
    n_clean: int = 7000,
    output_path: str = "antivirus_model/data/synthetic_dataset.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a complete synthetic dataset and save to CSV.

    Args:
        n_malware: Number of malware samples (default: 14000)
        n_clean: Number of clean samples (default: 7000)
        output_path: Path to save the CSV file
        seed: Random seed for reproducibility

    Returns:
        Combined DataFrame
    """
    print(f"[INFO] Generating synthetic dataset...")
    print(f"  Malware samples: {n_malware}")
    print(f"  Clean samples: {n_clean}")

    clean_df = generate_clean_samples(n=n_clean, seed=seed)
    malware_df = generate_malware_samples(n=n_malware, seed=seed + 1)

    # Combine and shuffle
    df = pd.concat([clean_df, malware_df], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Ensure feature columns are in correct order
    columns = ALL_FEATURES + ["label"]
    df = df[columns]

    # Save to CSV
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Dataset saved to: {output_path}")
    print(f"  Total samples: {len(df)}")
    print(f"  Features: {len(ALL_FEATURES)}")

    return df


if __name__ == "__main__":
    generate_dataset()
