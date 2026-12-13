# House Price Prediction — Linear Regression

A responsive, browser-based house price prediction demo using a linear regression model trained in the browser from the included educational sample data.

## Features
- Inputs: floor area, bedrooms, bathrooms, location and year built.
- Fits a multiple linear regression model locally using the sample dataset.
- Displays MAE, RMSE and R² from the in-sample training fit.
- No backend, API key, or sign-in needed for predictions.

## Run locally
Open `index.html` in a modern browser.

Optional Python training workflow:
```bash
pip install -r requirements.txt
python train_model.py
python -m pytest tests/
``

## Dataset limitation
The included 20-row dataset is a small synthetic/educational example, not a representative market dataset. Its metrics are in-sample and should not be interpreted as evidence of real-world accuracy. Replace it with a properly licensed, representative dataset and use a held-out test set before any real valuation use.

## Live demo
[Open House Price Predictor](https://huggingface.co/spaces/thrilokkotapati/house-price-predictor)

## License
MIT
