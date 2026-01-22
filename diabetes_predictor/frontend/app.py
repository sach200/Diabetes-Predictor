import streamlit as st
import requests
import json

# Backend API URL
API_URL = "http://localhost:8000"

st.title("🩺 Diabetes Predictor")
st.write("Enter your health parameters to predict diabetes likelihood")

# Input form
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
    glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
    blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.number_input("Insulin", min_value=0, max_value=500, value=80)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.1)
    age = st.number_input("Age", min_value=1, max_value=120, value=30)

if st.button("Predict Diabetes Risk"):
    # Prepare data for API
    data = {
        "pregnancies": pregnancies,
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "skin_thickness": skin_thickness,
        "insulin": insulin,
        "bmi": bmi,
        "diabetes_pedigree": diabetes_pedigree,
        "age": age
    }
    
    try:
        # Make API request
        response = requests.post(f"{API_URL}/predict", json=data)
        
        if response.status_code == 200:
            result = response.json()
            
            if result["prediction"] == 1:
                st.error(f"⚠️ {result['risk_level']} Risk of Diabetes (Probability: {result['probability']:.2%})")
                st.write("**Recommendations:**")
                st.write("- Consult with a healthcare professional")
                st.write("- Monitor blood glucose regularly")
            else:
                st.success(f"✅ {result['risk_level']} Risk of Diabetes (Probability: {result['probability']:.2%})")
                st.write("**Recommendations:**")
                st.write("- Continue maintaining a healthy lifestyle")
        else:
            st.error("Error connecting to prediction service")
            
    except requests.exceptions.ConnectionError:
        st.error("❌ Backend service not available. Please start the backend server first.")
        st.code("cd backend && python main.py")

st.info("💡 Make sure the backend server is running on http://localhost:8000")