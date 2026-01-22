from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os
from functools import lru_cache
import asyncio

app = FastAPI(title="Diabetes Predictor API")

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class HealthData(BaseModel):
    pregnancies: int
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    diabetes_pedigree: float
    age: int

# Train and save model
def train_model():
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic data
    X = np.random.rand(n_samples, 8)
    X[:, 0] = np.random.randint(0, 18, n_samples)  # pregnancies
    X[:, 1] = np.random.normal(120, 30, n_samples)  # glucose
    X[:, 2] = np.random.normal(70, 15, n_samples)  # blood_pressure
    X[:, 3] = np.random.normal(20, 10, n_samples)  # skin_thickness
    X[:, 4] = np.random.normal(80, 40, n_samples)  # insulin
    X[:, 5] = np.random.normal(25, 8, n_samples)  # bmi
    X[:, 6] = np.random.uniform(0.1, 2.5, n_samples)  # diabetes_pedigree
    X[:, 7] = np.random.randint(21, 81, n_samples)  # age
    
    # Create target
    risk_score = (X[:, 1] > 140) * 2 + (X[:, 5] > 30) * 1.5 + (X[:, 7] > 50) * 1
    y = (risk_score + np.random.normal(0, 1, n_samples) > 2.5).astype(int)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_scaled, y)
    
    joblib.dump(model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    return model, scaler

# Load or train model
if os.path.exists('model.pkl') and os.path.exists('scaler.pkl'):
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
else:
    model, scaler = train_model()

@app.get("/")
def root():
    return {"message": "Diabetes Predictor API"}

@app.post("/predict")
async def predict_diabetes(data: HealthData):
    input_data = np.array([[
        data.pregnancies, data.glucose, data.blood_pressure, data.skin_thickness,
        data.insulin, data.bmi, data.diabetes_pedigree, data.age
    ]])
    
    # Run prediction in thread pool for better async performance
    loop = asyncio.get_event_loop()
    input_scaled = await loop.run_in_executor(None, scaler.transform, input_data)
    prediction = await loop.run_in_executor(None, lambda: model.predict(input_scaled)[0])
    probability = await loop.run_in_executor(None, lambda: model.predict_proba(input_scaled)[0][1])
    
    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "risk_level": "High" if prediction == 1 else "Low"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)