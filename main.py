from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field


MODEL_PATH = Path("model.pkl")


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Sepal length in cm")
    sepal_width: float = Field(..., gt=0, description="Sepal width in cm")
    petal_length: float = Field(..., gt=0, description="Petal length in cm")
    petal_width: float = Field(..., gt=0, description="Petal width in cm")


class PredictionResponse(BaseModel):
    predicted_class_id: int
    predicted_species: str


if not MODEL_PATH.exists():
    raise RuntimeError("model.pkl not found. Run train_model.py before starting the API.")

model = joblib.load(MODEL_PATH)
app = FastAPI(title="Iris Species Prediction API", version="1.0.0")

SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Iris prediction API is running"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    input_values = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]
    class_id = int(model.predict(input_values)[0])
    return PredictionResponse(
        predicted_class_id=class_id,
        predicted_species=SPECIES[class_id],
    )
