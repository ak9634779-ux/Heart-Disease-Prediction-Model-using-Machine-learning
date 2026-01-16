import numpy as np
import pandas as pd
import pickle
import streamlit as st
from PIL import Image

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("💓 Heart Disease Prediction App")
st.write("This app predicts whether a person is likely to have heart disease using a trained Random Forest model.")

try:
    img = Image.open("heart_img.jpeg")
    st.image(img, width=200)
except:
    st.warning("⚠️ Heart image not found — please ensure 'heart_img.jpeg' is in the project folder.")

st.subheader("Enter Patient Details:")


col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=45)
    sex = st.selectbox("Sex", (0, 1), format_func=lambda x: "Female" if x == 0 else "Male")
    cp = st.selectbox("Chest Pain Type", (0, 1, 2, 3),
                      format_func=lambda x: ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"][x])
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=250, value=120)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", (0, 1), format_func=lambda x: "No" if x == 0 else "Yes")
    restecg = st.selectbox("Resting ECG Results", (0, 1, 2),
                           format_func=lambda x: ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"][x])

with col2:
    thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
    exang = st.selectbox("Exercise Induced Angina", (0, 1), format_func=lambda x: "No" if x == 0 else "Yes")
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox("Slope of Peak Exercise ST Segment", (0, 1, 2),
                         format_func=lambda x: ["Downsloping", "Flat", "Upsloping"][x])
    ca = st.number_input("Number of Major Vessels (0-3)", min_value=0, max_value=3, value=0)
    thal = st.selectbox("Thalassemia", (0, 1, 2),
                        format_func=lambda x: ["Normal", "Fixed Defect", "Reversible Defect"][x])

if st.button("🔍 Predict"):
    input_data = np.array([age, sex, cp, trestbps, chol, fbs, restecg,
                           thalach, exang, oldpeak, slope, ca, thal]).reshape(1, -1)

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    st.subheader("Prediction Result:")
    if prediction[0] != 0:
        st.success("✅ The person is **NOT likely** to have heart disease.")
    else:
        st.error("⚠️ The person is **LIKELY** to have heart disease.")


st.divider()
st.markdown("""
### ℹ️ About the Data
**Columns:**
- age — Patient's age  
- sex — (0 = Female, 1 = Male)  
- cp — Chest Pain Type (0–3)  
- trestbps — Resting blood pressure (mm Hg)  
- chol — Serum cholesterol (mg/dl)  
- fbs — Fasting blood sugar > 120 mg/dl  
- restecg — ECG results (0–2)  
- thalach — Max heart rate achieved  
- exang — Exercise induced angina  
- oldpeak — ST depression induced by exercise  
- slope — Slope of the peak exercise ST segment  
- ca — Number of major vessels (0–3)  
- thal — Thalassemia (0–2)  

🧠 **Model:** Random Forest Classifier  
📊 **Trained Accuracy:** ~94%  
🧪 **Test Accuracy:** ~88%  
""")
