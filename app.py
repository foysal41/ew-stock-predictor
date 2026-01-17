import gradio as gr
import pandas as pd
import pickle


# Load trained pipeline

with open("stock_price_pipeline.pkl", "rb") as file:
    model = pickle.load(file)


# Prediction logic

def predict_stock_price(Open, High, Low, Close, Volume, Close_data, Vol_data):

    # Create DataFrame with EXACT training column names
    input_df = pd.DataFrame([{
        "Open": Open,
        "High": High,
        "Low": Low,
        "Close": Close,
        "Volume": Volume,
        "Close_data": Close_data,
        "Vol_data": Vol_data
    }])

    # Prediction
    prediction = model.predict(input_df)[0]

    return f"Predicted Adj Close Price: {prediction:.2f}"


# Gradio Inputs

inputs = [
    gr.Number(label="Open"),
    gr.Number(label="High"),
    gr.Number(label="Low"),
    gr.Number(label="Close"),
    gr.Number(label="Volume"),
    gr.Number(label="Previous Close"),
    gr.Number(label="Previous Volume"),
]


# Interface

app = gr.Interface(
    fn=predict_stock_price,
    inputs=inputs,
    outputs="text",
    title="EW Stock Price Predictor",
    description="Predict next Adjusted Close price using Machine Learning"
)


# Launch App

app.launch(share=True)
