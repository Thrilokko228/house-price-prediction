"""
Linear Regression House Price Prediction - Training Script

This script:
1. Loads house price data
2. Preprocesses features (encoding, scaling)
3. Trains a Linear Regression model
4. Evaluates using MAE, MSE, RMSE, R²
5. Saves the trained model and scaler
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_data(data_path):
    """Load the house price dataset."""
    df = pd.read_csv(data_path)
    print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    return df


def preprocess_data(df):
    """Preprocess data: separate features and target, identify categorical/numeric."""
    target = "price"
    X = df.drop(columns=[target])
    y = df[target]

    numeric_features = ["size_sqft", "bedrooms", "bathrooms", "year_built"]
    categorical_features = ["location"]

    return X, y, numeric_features, categorical_features


def build_pipeline(numeric_features, categorical_features):
    """Build the preprocessing + model pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    return pipeline


def evaluate_model(y_true, y_pred):
    """Compute MAE, MSE, RMSE, R²."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }


def main():
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "house_data.csv")
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    # Load data
    df = load_data(data_path)

    # Preprocess
    X, y, numeric_features, categorical_features = preprocess_data(df)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    # Build and train pipeline
    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)
    print("Model trained successfully.")

    # Evaluate
    y_pred = pipeline.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)

    print("\n=== Model Evaluation ===")
    print(f"MAE:  ${metrics['mae']:,.2f}")
    print(f"MSE:  ${metrics['mse']:,.2f}")
    print(f"RMSE: ${metrics['rmse']:,.2f}")
    print(f"R²:   {metrics['r2']:.4f}")

    # Save model pipeline
    model_path = os.path.join(model_dir, "house_price_model.pkl")
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved to: {model_path}")

    # Save metrics
    metrics_path = os.path.join(model_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")

    # Save feature info
    feature_info = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "all_features": list(X.columns),
    }
    feature_path = os.path.join(model_dir, "feature_info.json")
    with open(feature_path, "w") as f:
        json.dump(feature_info, f, indent=2)
    print(f"Feature info saved to: {feature_path}")

    # Example prediction
    sample = pd.DataFrame(
        [{
            "size_sqft": 2000,
            "bedrooms": 4,
            "bathrooms": 3,
            "location": "Urban",
            "year_built": 2018,
        }]
    )
    pred = pipeline.predict(sample)[0]
    print(f"\nExample prediction (2000 sqft, 4 bed, 3 bath, Urban, 2018): ${pred:,.2f}")


if __name__ == "__main__":
    main()
