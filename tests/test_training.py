"""
Tests for the training pipeline components.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.ingest import generate_synthetic_data, compute_file_hash
from src.data.validate import (
    validate_dataset,
    check_missing_values,
    check_schema,
    check_target_distribution,
    ValidationResult,
)
from src.features.feature_engineering import FeatureEngineer
from src.models.train import RegressionNet


# ── Data Ingestion Tests ────────────────────────────────────────────────

class TestDataIngestion:
    def test_generate_synthetic_data_shape(self):
        df = generate_synthetic_data(n_samples=100, n_features=5)
        assert df.shape == (100, 6)  # 5 features + 1 target

    def test_generate_synthetic_data_columns(self):
        df = generate_synthetic_data(n_samples=50, n_features=3)
        expected = ["feature_0", "feature_1", "feature_2", "target"]
        assert list(df.columns) == expected

    def test_generate_synthetic_data_reproducibility(self):
        df1 = generate_synthetic_data(n_samples=50, random_seed=42)
        df2 = generate_synthetic_data(n_samples=50, random_seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_generate_synthetic_data_no_missing(self):
        df = generate_synthetic_data(n_samples=200)
        assert df.isna().sum().sum() == 0


# ── Data Validation Tests ───────────────────────────────────────────────

class TestDataValidation:
    def test_validate_clean_data(self):
        df = generate_synthetic_data(n_samples=200, n_features=5)
        result = validate_dataset(df, target_column="target")
        assert result.is_valid

    def test_check_missing_values_clean(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = check_missing_values(df)
        assert result.is_valid

    def test_check_missing_values_excessive(self):
        df = pd.DataFrame({"a": [1, None, None, None, None], "b": [1, 2, 3, 4, 5]})
        result = check_missing_values(df, max_missing_pct=5.0)
        assert not result.is_valid

    def test_check_schema_valid(self):
        df = pd.DataFrame({"f1": [1], "f2": [2], "target": [3]})
        result = check_schema(df, expected_columns=["f1", "f2"], target_column="target")
        assert result.is_valid

    def test_check_schema_missing_columns(self):
        df = pd.DataFrame({"f1": [1], "target": [3]})
        result = check_schema(df, expected_columns=["f1", "f2"], target_column="target")
        assert not result.is_valid

    def test_check_target_zero_variance(self):
        df = pd.DataFrame({"target": [5.0, 5.0, 5.0]})
        result = check_target_distribution(df, target_column="target")
        assert not result.is_valid

    def test_validation_result_summary(self):
        result = ValidationResult()
        result.add_error("test error")
        assert "FAILED" in result.summary()
        assert "test error" in result.summary()


# ── Feature Engineering Tests ───────────────────────────────────────────

class TestFeatureEngineering:
    def test_fit_transform_shapes(self):
        df = generate_synthetic_data(n_samples=100, n_features=5)
        engineer = FeatureEngineer(target_column="target", test_size=0.2)
        splits = engineer.fit_transform(df)

        assert splits["X_train"].shape[0] == 80
        assert splits["X_test"].shape[0] == 20
        assert splits["X_train"].shape[1] == 5
        assert len(splits["y_train"]) == 80

    def test_fit_transform_no_data_leakage(self):
        """Verify scaler is fitted only on training data."""
        df = generate_synthetic_data(n_samples=200, n_features=3)
        engineer = FeatureEngineer(target_column="target")
        splits = engineer.fit_transform(df)

        # Training data should be approximately zero-mean, unit-variance
        train_mean = np.abs(splits["X_train"].mean(axis=0))
        assert np.all(train_mean < 0.15)  # Close to 0

    def test_transform_consistency(self):
        df = generate_synthetic_data(n_samples=100, n_features=5)
        engineer = FeatureEngineer(target_column="target")
        engineer.fit_transform(df)

        new_df = df.drop(columns=["target"]).iloc[:5]
        transformed = engineer.transform(new_df)
        assert transformed.shape == (5, 5)

    def test_interaction_features(self):
        df = generate_synthetic_data(n_samples=50, n_features=5)
        engineer = FeatureEngineer(target_column="target")
        df_with_interactions = engineer.add_interaction_features(df)
        assert len(df_with_interactions.columns) > len(df.columns)


# ── Model Architecture Tests ───────────────────────────────────────────

class TestModel:
    def test_model_forward_pass(self):
        model = RegressionNet(input_dim=10, hidden_dims=[32, 16])
        x = torch.randn(8, 10)
        out = model(x)
        assert out.shape == (8,)

    def test_model_output_is_finite(self):
        model = RegressionNet(input_dim=5, hidden_dims=[16, 8])
        x = torch.randn(4, 5)
        out = model(x)
        assert torch.isfinite(out).all()

    def test_model_parameter_count(self):
        model = RegressionNet(input_dim=10, hidden_dims=[64, 32, 16])
        param_count = sum(p.numel() for p in model.parameters())
        assert param_count > 0

    def test_model_gradient_flow(self):
        model = RegressionNet(input_dim=5, hidden_dims=[16])
        x = torch.randn(4, 5)
        y = torch.randn(4)
        loss = torch.nn.MSELoss()(model(x), y)
        loss.backward()

        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert has_grad


# ── Integration Tests ───────────────────────────────────────────────────

class TestIntegration:
    def test_ingest_to_features_pipeline(self):
        """Test the data flow from ingestion through feature engineering."""
        df = generate_synthetic_data(n_samples=200, n_features=5)
        validation = validate_dataset(df, target_column="target")
        assert validation.is_valid

        engineer = FeatureEngineer(target_column="target")
        splits = engineer.fit_transform(df)

        assert splits["X_train"].shape[1] == 5
        assert not np.isnan(splits["X_train"]).any()
        assert not np.isnan(splits["y_train"]).any()

    def test_features_to_model_pipeline(self):
        """Test that engineered features can be fed to the model."""
        df = generate_synthetic_data(n_samples=100, n_features=10)
        engineer = FeatureEngineer(target_column="target")
        splits = engineer.fit_transform(df)

        model = RegressionNet(input_dim=10, hidden_dims=[32, 16])
        x = torch.from_numpy(splits["X_train"][:8])
        out = model(x)
        assert out.shape == (8,)
