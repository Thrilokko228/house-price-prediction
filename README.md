# House Price Prediction — Linear Regression

An interactive house-price estimation demo built with a Linear Regression model.

## Features

- Predicts an estimated price from floor area, bedrooms, bathrooms, location and construction year.
- Responsive interface for desktop and mobile.
- The browser fits the regression model from the included sample dataset and calculates predictions locally.
- No backend, external API, API key, or sign-in is required for predictions.

## Project structure

- `index.html` — browser-based prediction app.
- `data/house_data.csv` — sample dataset with 20 records across four locations.
- `train_model.py` — Python/scikit-learn training and evaluation workflow.
- `models/metrics.json` — reference training metrics from the Python workflow.
- `models/feature_info.json` — feature definitions.
- `tests/test_model.py` — model tests.
- `requirements.txt` — dependencies for the optional Python training workflow.

## Run locally

Open `index.html` in a modern browser to use the interactive predictor.

To retrain the Python model, install the dependencies and run:

```bash
pip install -r requirements.txt
python train_model.py
python -m pytest tests/
```

## Dataset and limitations

The included dataset is a small educational sample, not a representative housing-market dataset. Predictions and displayed training metrics are illustrative and must not be used as real property valuations, lending decisions, or investment decisions.

## Live demo

[Open House Price Prediction](https://huggingface.co/spaces/thrilokkotapati/house-price-prediction-static)

## License

MIT
