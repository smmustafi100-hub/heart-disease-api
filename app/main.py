from fastapi import FastAPI
import joblib
import numpy as np
from app.schemas import HeartDiseaseInput

app = FastAPI(
    title="Heart Disease Prediction API",
    description="API for predicting the presence of heart disease using Random Forest",
    version="1.0"
)

model = joblib.load("model/heart_model.joblib")

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API is running! Go to /docs to test."}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/info")
def model_info():
    return {
        "model_type": "Random Forest Classifier",
        "features": FEATURE_NAMES
    }

@app.post("/predict")
def predict(data: HeartDiseaseInput):
    features = np.array([[
        data.age, data.sex, data.cp, data.trestbps, data.chol,
        data.fbs, data.restecg, data.thalach, data.exang,
        data.oldpeak, data.slope, data.ca, data.thal
    ]])
    
    prediction = int(model.predict(features)[0])
    has_disease = bool(prediction == 1)
    
    return {
        "heart_disease": has_disease,
        "prediction": prediction,
        "result": "Heart Disease Present" if has_disease else "No Heart Disease"
    }