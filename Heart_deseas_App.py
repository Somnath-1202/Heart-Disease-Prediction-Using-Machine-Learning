import streamlit as st
import pandas as pd
import pickle

# Load the trained model (Random Forest / any classifier)
with open('HeartDisease.pkl', 'rb') as f:
    model = pickle.load(f)

# Set Streamlit app title and styling
st.set_page_config(page_title="❤️ Heart Disease Predictor", page_icon="💓")
st.title("💓 Heart Disease Prediction App")
st.markdown("""
Welcome to the **Heart Disease Prediction App**.

This app uses machine learning to predict whether a person is likely to have heart disease based on medical parameters.
""")

# Input Form
with st.form("Heart Disease Form"):
    age = st.number_input("Age", min_value=1, max_value=120, value=30)
    sex = st.selectbox("Sex", options=["Male", "Female"])
    cp = st.selectbox("Chest Pain Type (cp)", options=["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
    chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=["Yes", "No"])
    restecg = st.selectbox("Resting Electrocardiographic Results", options=["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=["Yes", "No"])
    oldpeak = st.slider("ST depression induced by exercise", min_value=0.0, max_value=6.0, step=0.1, value=1.0)
    slope = st.selectbox("Slope of the peak exercise ST segment", options=["Upsloping", "Flat", "Downsloping"])
    ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy (0-3)", options=[0, 1, 2, 3])
    thal_encoded = st.selectbox("Thalassemia", options=["Normal", "Fixed Defect", "Reversible Defect"])

    submit = st.form_submit_button("🔍 Predict")

if submit:
    # Convert inputs to numerical format (Assume the model was trained on these)
    sex = 1 if sex == "Male" else 0
    cp_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}
    restecg_map = {"Normal": 0, "ST-T Wave Abnormality": 1, "Left Ventricular Hypertrophy": 2}
    fbs = 1 if fbs == "Yes" else 0
    exang = 1 if exang == "Yes" else 0
    slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
    thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}

    # DataFrame for prediction
    input_data = pd.DataFrame([[
        age, sex, cp_map[cp], trestbps, chol, fbs,
        restecg_map[restecg], thalach, exang, oldpeak,
        slope_map[slope], ca, thal_map[thal_encoded]
    ]], columns=[
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak",
        "slope", "ca", "thal_encoded"
    ])

    # Prediction
    prediction = model.predict(input_data)[0]
    result = "🚫 High Risk of Heart Disease" if prediction == 1 else "✅ No Heart Disease Detected"

    # Output
    st.markdown("---")
    st.subheader("🩺 Prediction Result")
    st.success(result if prediction == 0 else "")
    st.error(result if prediction == 1 else "")
