# 🩺 Diabetes Predictor

A machine learning web app with separate frontend and backend to predict diabetes likelihood.

## Project Structure
```
diabetes_predictor/
├── backend/
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── app.py
│   └── requirements.txt
└── README.md
```

## Setup & Run

### Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
python main.py
```
Backend runs on: http://localhost:8000

### Frontend (Streamlit)
```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```
Frontend runs on: http://localhost:8501

## Features
- FastAPI backend with ML model
- Streamlit frontend interface
- Real-time diabetes risk prediction
- Health parameter input form
- Risk assessment with recommendations

## API Endpoints
- `GET /` - API status
- `POST /predict` - Diabetes prediction

## Usage
1. Start backend server
2. Start frontend app
3. Enter health parameters
4. Get diabetes risk prediction