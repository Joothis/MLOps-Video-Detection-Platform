"""
Feature Engineering Module
==========================
Transforms raw data into model-ready features.
Handles scaling, encoding, feature selection, and train/test splitting.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

PROCESSED_DATA_DIR = Path("data/processed")


class FeatureEngineer:
    """Transforms raw data into training-ready features."""

    def __init__(self, target_column: str = "target", test_size: float = 0.2, random_seed: int = 42):
        self.target_column = target_column
        self.test_size = test_size
        self.random_seed = random_seed
        self.scaler = StandardScaler()
        self.feature_columns: list[str] = []

    def fit_transform(self, df: pd.DataFrame) -> dict:
        """
        Fit on the data and return train/test splits as numpy arrays.
        Returns a dict with keys: X_train, X_test, y_train, y_test, feature_columns.
        """
        df = self._handle_missing_values(df)
        self.feature_columns = [c for c in df.columns if c != self.target_column]

        X = df[self.feature_columns].values.astype(np.float32)
        y = df[self.target_column].values.astype(np.float32)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_seed
        )

        # Fit scaler on train only to prevent data leakage
        X_train = self.scaler.fit_transform(X_train).astype(np.float32)
        X_test = self.scaler.transform(X_test).astype(np.float32)

        logger.info(f"Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")
        logger.info(f"Features: {len(self.feature_columns)}")

        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "feature_columns": self.feature_columns,
        }

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using the already-fitted scaler."""
        df = self._handle_missing_values(df)
        X = df[self.feature_columns].values.astype(np.float32)
        return self.scaler.transform(X).astype(np.float32)

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values with column medians."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df.copy()
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        return df

    def add_interaction_features(self, df: pd.DataFrame, pairs: Optional[list[tuple]] = None) -> pd.DataFrame:
        """Add pairwise interaction features for selected column pairs."""
        df = df.copy()
        if pairs is None:
            feature_cols = [c for c in df.columns if c != self.target_column]
            # Default: interactions between first 3 features only
            pairs = [(feature_cols[i], feature_cols[j])
                     for i in range(min(3, len(feature_cols)))
                     for j in range(i + 1, min(3, len(feature_cols)))]

        for col_a, col_b in pairs:
            df[f"{col_a}_x_{col_b}"] = df[col_a] * df[col_b]
            logger.info(f"Added interaction: {col_a} x {col_b}")

        return df

    def save_processed_data(self, splits: dict, prefix: str = "dataset") -> None:
        """Save processed splits to disk."""
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        for key in ["X_train", "X_test", "y_train", "y_test"]:
            path = PROCESSED_DATA_DIR / f"{prefix}_{key}.npy"
            np.save(path, splits[key])
            logger.info(f"Saved {key} to {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data.ingest import generate_synthetic_data

    df = generate_synthetic_data(n_samples=1000, n_features=10)
    engineer = FeatureEngineer(target_column="target")
    splits = engineer.fit_transform(df)
    engineer.save_processed_data(splits)
    print(f"Train shape: {splits['X_train'].shape}")
    print(f"Test shape: {splits['X_test'].shape}")
