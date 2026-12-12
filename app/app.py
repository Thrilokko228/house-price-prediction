"""
Gradio App for House Price Prediction

An interactive web interface for predicting house prices using a trained
Linear Regression model. Suitable for Hugging Face Spaces deployment.
"""

import gradio as gr
import pandas as pd
import joblib
import os


# Locate model relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)  # house_price_prediction/
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "house_price_model.pkl")

# Load model
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    MODEL_LOADED = True
else:
    model = None
    MODEL_LOADED = False


LOCATIONS = ["Downtown", "Suburb", "Rural", "Urban"]


def predict_price(size_sqft, bedrooms, bathrooms, location, year_built):
    """Predict house price from user inputs."""
    if not MODEL_LOADED:
        return "Model not loaded. Please train the model first."

    try:
        input_df = pd.DataFrame(
            [{
                "size_sqft": float(size_sqft),
                "bedrooms": int(bedrooms),
                "bathrooms": int(bathrooms),
                "location": location,
                "year_built": int(year_built),
            }]
        )

        prediction = model.predict(input_df)[0]
        return f"${prediction:,.2f}"

    except Exception as e:
        return f"Error: {str(e)}"


# Build Gradio interface
demo = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Slider(minimum=500, maximum=5000, value=1500, step=50, label="Size (sq ft)"),
        gr.Slider(minimum=1, maximum=6, value=3, step=1, label="Bedrooms"),
        gr.Slider(minimum=1, maximum=4, value=2, step=1, label="Bathrooms"),
        gr.Dropdown(choices=LOCATIONS, value="Suburb", label="Location"),
        gr.Slider(minimum=1950, maximum=2026, value=2015, step=1, label="Year Built"),
    ],
    outputs=gr.Textbox(label="Predicted Price"),
    title="House Price Prediction",
    description=(
        "Enter house details to get a price prediction using a trained "
        "Linear Regression model. Trained on house data across Downtown, "
        "Suburb, Urban, and Rural locations."
    ),
    examples=[
        [2000, 3, 2, "Suburb", 2015],
        [2500, 4, 3, "Downtown", 2020],
        [1200, 2, 1, "Rural", 2005],
        [1800, 3, 2, "Urban", 2017],
    ],
)

if __name__ == "__main__":
    demo.launch()
