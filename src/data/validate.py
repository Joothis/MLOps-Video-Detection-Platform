"""
Data Validation Module
======================
Validates data quality before it enters the training pipeline.
Catches schema mismatches, missing values, outliers, and distribution shifts.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Container for data validation results."""

    is_valid: bool = True
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def add_error(self, msg: str):
        self.errors.append(msg)
        self.is_valid = False

    def add_warning(self, msg: str):
        self.warnings.append(msg)

    def summary(self) -> str:
        status = "PASSED" if self.is_valid else "FAILED"
        lines = [f"Validation {status}"]
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        return "\n".join(lines)


def check_schema(
    df: pd.DataFrame,
    expected_columns: list[str],
    target_column: str = "target",
) -> ValidationResult:
    """Validate that the DataFrame has the expected schema."""
    result = ValidationResult()

    missing = set(expected_columns) - set(df.columns)
    if missing:
        result.add_error(f"Missing columns: {missing}")

    extra = set(df.columns) - set(expected_columns) - {target_column}
    if extra:
        result.add_warning(f"Unexpected columns (will be ignored): {extra}")

    if target_column not in df.columns:
        result.add_error(f"Target column '{target_column}' not found")

    return result


def check_missing_values(
    df: pd.DataFrame,
    max_missing_pct: float = 5.0,
) -> ValidationResult:
    """Check for excessive missing values."""
    result = ValidationResult()
    total = len(df)

    for col in df.columns:
        missing_count = df[col].isna().sum()
        missing_pct = (missing_count / total) * 100

        if missing_pct > max_missing_pct:
            result.add_error(
                f"Column '{col}' has {missing_pct:.1f}% missing values "
                f"(threshold: {max_missing_pct}%)"
            )
        elif missing_count > 0:
            result.add_warning(
                f"Column '{col}' has {missing_count} missing values ({missing_pct:.1f}%)"
            )

    result.stats["missing_counts"] = df.isna().sum().to_dict()
    return result


def check_numerical_ranges(
    df: pd.DataFrame,
    z_score_threshold: float = 5.0,
) -> ValidationResult:
    """Detect extreme outliers using z-score."""
    result = ValidationResult()
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) == 0:
            continue

        mean = series.mean()
        std = series.std()
        if std == 0:
            continue

        z_scores = ((series - mean) / std).abs()
        outlier_count = (z_scores > z_score_threshold).sum()

        if outlier_count > 0:
            result.add_warning(
                f"Column '{col}' has {outlier_count} extreme outliers "
                f"(|z| > {z_score_threshold})"
            )

    return result


def check_target_distribution(
    df: pd.DataFrame,
    target_column: str = "target",
) -> ValidationResult:
    """Basic checks on target variable distribution."""
    result = ValidationResult()

    if target_column not in df.columns:
        result.add_error(f"Target column '{target_column}' not found")
        return result

    target = df[target_column].dropna()
    result.stats["target_mean"] = float(target.mean())
    result.stats["target_std"] = float(target.std())
    result.stats["target_min"] = float(target.min())
    result.stats["target_max"] = float(target.max())

    if target.std() == 0:
        result.add_error("Target variable has zero variance")

    if len(target) < 100:
        result.add_warning(f"Small dataset: only {len(target)} samples")

    return result


def validate_dataset(
    df: pd.DataFrame,
    expected_columns: Optional[list[str]] = None,
    target_column: str = "target",
    max_missing_pct: float = 5.0,
) -> ValidationResult:
    """
    Run all validation checks on a dataset.
    Returns an aggregated ValidationResult.
    """
    combined = ValidationResult()

    checks = [
        check_missing_values(df, max_missing_pct),
        check_numerical_ranges(df),
        check_target_distribution(df, target_column),
    ]

    if expected_columns:
        checks.insert(0, check_schema(df, expected_columns, target_column))

    for check_result in checks:
        combined.errors.extend(check_result.errors)
        combined.warnings.extend(check_result.warnings)
        combined.stats.update(check_result.stats)

    combined.is_valid = len(combined.errors) == 0
    logger.info(combined.summary())
    return combined


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data.ingest import generate_synthetic_data

    df = generate_synthetic_data(n_samples=500, n_features=5)
    result = validate_dataset(df, target_column="target")
    print(result.summary())
