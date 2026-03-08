"""
Data Ingestion Module
=====================
Handles loading raw data from various sources (local files, URLs, cloud storage)
and saving to the raw data directory for downstream processing.
"""

import os
import logging
import hashlib
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")


def compute_file_hash(filepath: Path) -> str:
    """Compute SHA-256 hash of a file for integrity verification."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_csv_data(filepath: str, **kwargs) -> pd.DataFrame:
    """Load data from a CSV file with validation."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(path, **kwargs)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def generate_synthetic_data(
    n_samples: int = 1000,
    n_features: int = 10,
    noise_level: float = 0.1,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic tabular data for training demos.
    Produces a regression dataset with known signal + noise.
    """
    rng = np.random.default_rng(random_seed)

    feature_names = [f"feature_{i}" for i in range(n_features)]
    X = rng.standard_normal((n_samples, n_features))

    # True weights — known ground truth for evaluation
    true_weights = rng.standard_normal(n_features)
    y = X @ true_weights + noise_level * rng.standard_normal(n_samples)

    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    logger.info(f"Generated synthetic dataset: {n_samples} samples, {n_features} features")
    return df


def save_raw_data(df: pd.DataFrame, filename: str) -> Path:
    """Save a DataFrame to the raw data directory."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RAW_DATA_DIR / filename
    df.to_csv(output_path, index=False)
    file_hash = compute_file_hash(output_path)
    logger.info(f"Saved raw data to {output_path} (SHA-256: {file_hash[:12]}...)")
    return output_path


def ingest_data(
    source: Optional[str] = None,
    synthetic: bool = True,
    n_samples: int = 1000,
    n_features: int = 10,
) -> pd.DataFrame:
    """
    Main ingestion entrypoint. Either loads from a source file
    or generates synthetic data for demo purposes.
    """
    if synthetic or source is None:
        logger.info("Generating synthetic dataset for demo")
        df = generate_synthetic_data(n_samples=n_samples, n_features=n_features)
        save_raw_data(df, "synthetic_data.csv")
    else:
        df = load_csv_data(source)
        save_raw_data(df, Path(source).name)

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = ingest_data(synthetic=True, n_samples=2000, n_features=10)
    print(f"Ingested data shape: {df.shape}")
    print(df.head())
