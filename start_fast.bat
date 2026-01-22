@echo off
echo Starting optimized services...

echo [1/3] Starting FastAPI backend...
start "FastAPI" cmd /k "cd diabetes_predictor\backend && uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4"

echo [2/3] Starting Django backend...
start "Django" cmd /k "python manage.py runserver 8001"

echo [3/3] Starting Streamlit frontend...
start "Streamlit" cmd /k "streamlit run app.py --server.port 8501 --server.enableCORS false"

echo All services started!
echo FastAPI: http://localhost:8000
echo Django: http://localhost:8001  
echo Streamlit: http://localhost:8501
echo Diabetes Predictor: Open diabetes_predictor/frontend/index.html

pause