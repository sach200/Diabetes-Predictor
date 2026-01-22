import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json

# Generate sample diabetes dataset
@st.cache_data
def load_data():
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic diabetes data
    data = {
        'pregnancies': np.random.randint(0, 18, n_samples),
        'glucose': np.random.normal(120, 30, n_samples),
        'blood_pressure': np.random.normal(70, 15, n_samples),
        'skin_thickness': np.random.normal(20, 10, n_samples),
        'insulin': np.random.normal(80, 40, n_samples),
        'bmi': np.random.normal(25, 8, n_samples),
        'diabetes_pedigree': np.random.uniform(0.1, 2.5, n_samples),
        'age': np.random.randint(21, 81, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create target based on risk factors
    risk_score = (
        (df['glucose'] > 140) * 2 +
        (df['bmi'] > 30) * 1.5 +
        (df['age'] > 50) * 1 +
        (df['blood_pressure'] > 80) * 0.5 +
        (df['diabetes_pedigree'] > 1.5) * 1
    )
    df['diabetes'] = (risk_score + np.random.normal(0, 1, n_samples) > 2.5).astype(int)
    
    return df

# Train model
@st.cache_resource
def train_model():
    df = load_data()
    X = df.drop('diabetes', axis=1)
    y = df['diabetes']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    return model, scaler

# Streamlit app
st.set_page_config(page_title="Diabetes Predictor", page_icon="🩺", layout="wide")
st.title("🩺 Advanced Diabetes Predictor")

# Initialize session state
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []
if 'user_profile' not in st.session_state:
    st.session_state.user_profile = {}

# Sidebar
st.sidebar.title("📋 Menu")
page = st.sidebar.selectbox("Select Page", ["🏠 Predictor", "📈 History", "👥 Profile", "📊 Analytics"])

if page == "🏠 Predictor":
    st.write("Enter your health parameters to predict diabetes likelihood")
    
    # Load model
    model, scaler = train_model()
    
    # Feature 11: Quick presets
    st.markdown("### ⚡ Quick Presets")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("👶 Young Adult"):
            st.session_state.preset = {'age': 25, 'pregnancies': 0, 'glucose': 90, 'bmi': 22}
    with col2:
        if st.button("👩 Middle Age"):
            st.session_state.preset = {'age': 45, 'pregnancies': 2, 'glucose': 110, 'bmi': 28}
    with col3:
        if st.button("👵 Senior"):
            st.session_state.preset = {'age': 65, 'pregnancies': 3, 'glucose': 130, 'bmi': 30}
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, 
                                    value=st.session_state.get('preset', {}).get('pregnancies', 0))
        glucose = st.number_input("Glucose Level", min_value=0, max_value=300, 
                                value=st.session_state.get('preset', {}).get('glucose', 120))
        blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
        skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
    
    with col2:
        insulin = st.number_input("Insulin", min_value=0, max_value=500, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, 
                            value=st.session_state.get('preset', {}).get('bmi', 25.0), step=0.1)
        diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.1)
        age = st.number_input("Age", min_value=1, max_value=120, 
                            value=st.session_state.get('preset', {}).get('age', 30))

    if st.button("🔮 Predict Diabetes Risk"):
        # Prepare input data
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, 
                               insulin, bmi, diabetes_pedigree, age]])
        
        # Scale input data
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Feature 12: Risk categorization
        if probability[1] < 0.3:
            risk_level = "Low"
            risk_color = "green"
        elif probability[1] < 0.7:
            risk_level = "Medium"
            risk_color = "orange"
        else:
            risk_level = "High"
            risk_color = "red"
        
        # Display results
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Risk Level", risk_level)
        with col2:
            st.metric("Probability", f"{probability[1]:.1%}")
        with col3:
            st.metric("Confidence", f"{max(probability):.1%}")
        
        # Feature 13: Visual risk indicator
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = probability[1] * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Diabetes Risk %"},
            gauge = {'axis': {'range': [None, 100]},
                    'bar': {'color': risk_color},
                    'steps': [{'range': [0, 30], 'color': "lightgreen"},
                             {'range': [30, 70], 'color': "yellow"},
                             {'range': [70, 100], 'color': "lightcoral"}]}))
        st.plotly_chart(fig)
        
        # Feature 14: Save to history
        prediction_record = {
            'timestamp': datetime.now(),
            'inputs': {'pregnancies': pregnancies, 'glucose': glucose, 'blood_pressure': blood_pressure,
                      'skin_thickness': skin_thickness, 'insulin': insulin, 'bmi': bmi,
                      'diabetes_pedigree': diabetes_pedigree, 'age': age},
            'prediction': prediction,
            'probability': probability[1],
            'risk_level': risk_level
        }
        st.session_state.predictions_history.append(prediction_record)
        
        # Display recommendations
        if prediction == 1:
            st.error(f"⚠️ {risk_level} Risk of Diabetes (Probability: {probability[1]:.2%})")
            st.write("**Recommendations:**")
            st.write("- Consult with a healthcare professional")
            st.write("- Monitor blood glucose regularly")
            st.write("- Maintain a healthy diet and exercise routine")
        else:
            st.success(f"✅ {risk_level} Risk of Diabetes (Probability: {probability[1]:.2%})")
            st.write("**Recommendations:**")
            st.write("- Continue maintaining a healthy lifestyle")
            st.write("- Regular health check-ups are still important")

elif page == "📈 History":
    st.markdown("### 📈 Prediction History")
    
    if st.session_state.predictions_history:
        # Feature 15: History table
        history_df = pd.DataFrame([
            {
                'Date': record['timestamp'].strftime('%Y-%m-%d %H:%M'),
                'Risk Level': record['risk_level'],
                'Probability': f"{record['probability']:.1%}",
                'BMI': record['inputs']['bmi'],
                'Glucose': record['inputs']['glucose'],
                'Age': record['inputs']['age']
            } for record in st.session_state.predictions_history
        ])
        st.dataframe(history_df)
        
        # Feature 16: Trend chart
        if len(st.session_state.predictions_history) > 1:
            dates = [r['timestamp'] for r in st.session_state.predictions_history]
            probs = [r['probability'] for r in st.session_state.predictions_history]
            
            fig = px.line(x=dates, y=probs, title="Risk Trend Over Time")
            fig.update_yaxis(title="Risk Probability")
            st.plotly_chart(fig)
        
        # Feature 17: Export history
        csv = history_df.to_csv(index=False)
        st.download_button("📄 Download History", csv, "diabetes_history.csv")
    else:
        st.info("No prediction history available")

elif page == "👥 Profile":
    st.markdown("### 👥 User Profile")
    
    # Feature 18: User profile management
    name = st.text_input("Name", value=st.session_state.user_profile.get('name', ''))
    email = st.text_input("Email", value=st.session_state.user_profile.get('email', ''))
    medical_history = st.text_area("Medical History", value=st.session_state.user_profile.get('medical_history', ''))
    
    if st.button("💾 Save Profile"):
        st.session_state.user_profile = {
            'name': name,
            'email': email,
            'medical_history': medical_history
        }
        st.success("Profile saved!")

elif page == "📊 Analytics":
    st.markdown("### 📊 Risk Analytics")
    
    if st.session_state.predictions_history:
        # Feature 19: Risk distribution
        risk_levels = [r['risk_level'] for r in st.session_state.predictions_history]
        risk_counts = pd.Series(risk_levels).value_counts()
        
        fig = px.pie(values=risk_counts.values, names=risk_counts.index, title="Risk Level Distribution")
        st.plotly_chart(fig)
        
        # Feature 20: Average metrics
        avg_prob = np.mean([r['probability'] for r in st.session_state.predictions_history])
        st.metric("Average Risk Probability", f"{avg_prob:.1%}")
    else:
        st.info("No data for analytics")

# Model info
with st.expander("About this model"):
    st.write("This diabetes predictor uses a Random Forest classifier trained on synthetic health data.")
    st.write("**Features used:** Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age")
    st.write("**Note:** This is for educational purposes only and should not replace professional medical advice.")