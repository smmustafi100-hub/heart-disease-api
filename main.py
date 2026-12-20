from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(
    title="Heart Disease Prediction API",
    description="API for predicting the presence of heart disease using Random Forest",
    version="1.0"
)

model = joblib.load("model/heart_model.joblib")

class HeartDiseaseInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 52,
                "sex": 1,
                "cp": 0,
                "trestbps": 125,
                "chol": 212,
                "fbs": 0,
                "restecg": 1,
                "thalach": 168,
                "exang": 0,
                "oldpeak": 1.0,
                "slope": 2,
                "ca": 2,
                "thal": 3
            }
        }
    }

@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API is running! Go to /docs to test."}

@app.post("/predict")
def predict(data: HeartDiseaseInput):
    features = np.array([[
        data.age, data.sex, data.cp, data.trestbps, data.chol,
        data.fbs, data.restecg, data.thalach, data.exang,
        data.oldpeak, data.slope, data.ca, data.thal
    ]])

    prediction = model.predict(features)[0]
    result = "Heart Disease Present" if prediction == 1 else "No Heart Disease"

    return {
        "prediction": int(prediction),
        "result": result
    }