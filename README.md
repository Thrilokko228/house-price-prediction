# House Price Prediction — Linear Regression

A complete Linear Regression project for predicting house prices based on
features such as size, bedrooms, bathrooms, location, and year built.

## Project Structure

```
house_price_prediction/
├── data/
│   └── house_data.csv          # Sample house price data (multiple locations)
├── models/
│   ├── house_price_model.pkl   # Trained Linear Regression model
│   ├── metrics.json            # Evaluation metrics (MAE, MSE, RMSE, R²)
│   └── feature_info.json       # Feature metadata
├── app/
│   └── app.py                  # Gradio web interface
├── train_model.py              # Training script (preprocess, train, evaluate)
├── tests/
│   └── test_model.py           # Unit tests
├── notebooks/                  # Jupyter notebooks (optional)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── .gitignore                  # Git ignore rules
```

## Features

- **Data**: Sample dataset covering 20 houses across 4 locations
  (Downtown, Suburb, Urban, Rural)
- **Preprocessing**: Standard scaling for numeric features, one-hot encoding
  for categorical location
- **Model**: Scikit-learn Linear Regression wrapped in a pipeline
- **Evaluation**: MAE, MSE, RMSE, R² metrics
- **Prediction**: Gradio web interface for interactive price prediction
- **Tests**: Unit tests verifying data loading, model training, and prediction

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train_model.py
```

This loads the data, preprocesses it, trains a Linear Regression model,
evaluates it (MAE, MSE, RMSE, R²), and saves the model to `models/`.

### 3. Run the Gradio app

```bash
python app/app.py
```

Open the URL shown in the terminal (typically http://127.0.0.1:7860) to
use the interactive price prediction interface.

### 4. Run tests

```bash
python -m pytest tests/
```

## Model Metrics

After training, view `models/metrics.json` for evaluation results:

| Metric | Description |
|--------|-------------|
| MAE    | Mean Absolute Error |
| MSE    | Mean Squared Error |
| RMSE   | Root Mean Squared Error |
| R²     | Coefficient of Determination |

## Sample Data

The dataset includes 20 houses across four locations:

| Location  | Sample Size | Price Range |
|-----------|-------------|-------------|
| Downtown  | 5           | $350K - $580K |
| Suburb    | 5           | $240K - $340K |
| Urban     | 5           | $310K - $450K |
| Rural     | 5           | $140K - $180K |

## Deployment to Hugging Face Spaces

1. Create a new public Space on Hugging Face (SDK: Gradio)
2. Upload all files from this repository
3. Ensure `requirements.txt` includes `gradio`
4. The app will build and deploy automatically

## License

MIT License
