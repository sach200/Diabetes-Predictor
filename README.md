# 🩺 Diabetes Predictor

AI-powered diabetes risk assessment tool with multiple interfaces and advanced analytics.

## Features

- **Smart Risk Prediction** - Random Forest ML algorithm for accurate diabetes risk assessment
- **Multiple Interfaces** - FastAPI backend, HTML frontend, and Streamlit dashboard
- **Real-time Analysis** - Instant risk calculation with probability scores
- **Visual Risk Indicators** - Interactive gauges and charts
- **Prediction History** - Track risk trends over time
- **User Profiles** - Save medical history and personal information

## Tech Stack

- **Backend:** FastAPI with async support
- **ML Model:** Random Forest Classifier with StandardScaler
- **Frontend:** Responsive HTML/CSS/JavaScript
- **Dashboard:** Streamlit with Plotly visualizations
- **Libraries:** NumPy, Pandas, Scikit-learn

## Quick Start

### FastAPI Backend
```bash
cd diabetes_predictor/backend
pip install fastapi uvicorn scikit-learn numpy joblib
python main.py
```

### HTML Frontend
Open `diabetes_predictor/frontend/index.html` in browser

### Streamlit Dashboard
```bash
pip install streamlit plotly pandas scikit-learn numpy
streamlit run diabetes_predictor.py
```

## Health Parameters

- Pregnancies, Glucose Level, Blood Pressure
- Skin Thickness, Insulin, BMI
- Diabetes Pedigree Function, Age

## Risk Categories

- **Low Risk** (<30%) - Green indicator
- **Medium Risk** (30-70%) - Orange indicator  
- **High Risk** (>70%) - Red indicator

## Note

For educational purposes only - not a substitute for professional medical advice.