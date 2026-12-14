
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

# Load saved model and scaler
model = joblib.load("model/iris_model.pkl")
scaler = joblib.load("model/iris_scaler.pkl")

# Create FastAPI application
app = FastAPI(
    title="Iris Flower Prediction API",
    description="An ML API to predict Iris flower species",
    version="1.0"
)

# Define input data format
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Home route
@app.get("/")
def home():
    return {
        "message": "Welcome to Iris Flower Prediction API",
        "status": "API is running"
    }

# Prediction route
@app.post("/predict")
def predict(data: IrisInput):

    # Convert input into DataFrame
    input_data = pd.DataFrame(
        [[
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]],
        columns=[
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)"
        ]
    )

    # Apply saved scaler
    scaled_data = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(scaled_data)[0]

    # Convert numerical output into flower name
    flower_names = ["setosa", "versicolor", "virginica"]

    return {
        "prediction": int(prediction),
        "flower_name": flower_names[prediction]
    }