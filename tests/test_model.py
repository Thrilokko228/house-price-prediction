"""
Unit tests for the House Price Prediction project.

Tests cover:
- Data loading and integrity
- Model training produces valid metrics
- Prediction produces reasonable outputs
- Model file exists after training
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

import pytest

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from train_model import load_data, preprocess_data, build_pipeline, evaluate_model


class TestDataLoading:
    """Tests for data loading."""

    def test_load_data_returns_dataframe(self):
        data_path = os.path.join(PROJECT_ROOT, "data", "house_data.csv")
        df = load_data(data_path)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "price" in df.columns

    def test_data_has_expected_columns(self):
        data_path = os.path.join(PROJECT_ROOT, "data", "house_data.csv")
        df = load_data(data_path)
        expected = {"size_sqft", "bedrooms", "bathrooms", "location", "year_built", "price"}
        assert expected.issubset(set(df.columns))

    def test_data_covers_multiple_locations(self):
        data_path = os.path.join(PROJECT_ROOT, "data", "house_data.csv")
        df = load_data(data_path)
        locations = set(df["location"].unique())
        assert "Downtown" in locations
        assert "Suburb" in locations
        assert "Urban" in locations
        assert "Rural" in locations


class TestPreprocessing:
    """Tests for data preprocessing."""

    def test_preprocess_returns_X_y(self):
        data_path = os.path.join(PROJECT_ROOT, "data", "house_data.csv")
        df = load_data(data_path)
        X, y, num_feat, cat_feat = preprocess_data(df)
        assert X.shape[0] == len(y)
        assert "price" not in X.columns
        assert "size_sqft" in num_feat
        assert "location" in cat_feat


class TestModelTraining:
    """Tests for model training and evaluation."""

    def test_pipeline_trains_and_predicts(self):
        data_path = os.path.join(PROJECT_ROOT, "data", "house_data.csv")
        df = load_data(data_path)
        X, y, num_feat, cat_feat = preprocess_data(df)

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        pipeline = build_pipeline(num_feat, cat_feat)
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_test)
        assert len(preds) == len(y_test)
        assert all(p > 0 for p in preds)  # All predictions positive

    def test_metrics_are_reasonable(self):
        data_path = os.path.join(PROJECT_ROOT, "data", "house_data.csv")
        df = load_data(data_path)
        X, y, num_feat, cat_feat = preprocess_data(df)

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        pipeline = build_pipeline(num_feat, cat_feat)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = evaluate_model(y_test, y_pred)
        assert metrics["r2"] > 0.5, f"R² too low: {metrics['r2']}"
        assert metrics["mae"] > 0
        assert metrics["rmse"] > 0


class TestModelArtifacts:
    """Tests for saved model artifacts."""

    def test_model_file_exists(self):
        model_path = os.path.join(PROJECT_ROOT, "models", "house_price_model.pkl")
        assert os.path.exists(model_path), "Model file not found. Run train_model.py first."

    def test_model_can_predict(self):
        model_path = os.path.join(PROJECT_ROOT, "models", "house_price_model.pkl")
        if not os.path.exists(model_path):
            pytest.skip("Model file not found")

        pipeline = joblib.load(model_path)
        sample = pd.DataFrame([{
            "size_sqft": 2000,
            "bedrooms": 4,
            "bathrooms": 3,
            "location": "Urban",
            "year_built": 2018,
        }])
        pred = pipeline.predict(sample)[0]
        assert pred > 0, f"Prediction should be positive, got {pred}"

    def test_metrics_file_exists(self):
        metrics_path = os.path.join(PROJECT_ROOT, "models", "metrics.json")
        assert os.path.exists(metrics_path), "Metrics file not found"

        with open(metrics_path) as f:
            metrics = json.load(f)
        assert "r2" in metrics
        assert "mae" in metrics
        assert "mse" in metrics
        assert "rmse" in metrics


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
