# Heart Disease Prediction API

A FastAPI-based Machine Learning web service containerized with Docker and deployed on Render to predict the presence of heart disease using a Random Forest Classifier.

## Live Deployment
- **Live API URL:** https://heart-disease-api-n4m3.onrender.com
- **Swagger UI Documentation:** https://heart-disease-api-n4m3.onrender.com/docs

## API Endpoints
- `GET /health` — Check API health status
- `GET /info` — View model type and required input features
- `POST /predict` — Predict heart disease (`heart_disease: true/false`) from patient metrics