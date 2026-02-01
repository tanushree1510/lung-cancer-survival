import streamlit as st
import numpy as np
from joblib import load

# Load trained artifacts
model = load("models/best_model.pkl")
scaler = load("models/scaler.pkl")
encoders = load("models/encoders.pkl")

st.title("Lung Cancer Survival Prediction")

# -------- User Inputs --------
age = st.number_input("Age", 20, 100, step=1)
bmi = st.number_input("BMI", 10.0, 50.0)
chol = st.number_input("Cholesterol Level", 100.0, 400.0)

gender = st.selectbox("Gender", encoders["gender"].classes_)
stage = st.selectbox("Cancer Stage", encoders["cancer_stage"].classes_)
smoking = st.selectbox("Smoking Status", encoders["smoking_status"].classes_)

# -------- Defaults for non-UI / numeric fields --------
country = encoders["country"].classes_[0]
family_history = encoders["family_history"].classes_[0]
treatment = encoders["treatment_type"].classes_[0]

# These were numeric in training → no encoders
hypertension = 0
asthma = 0
cirrhosis = 0
other_cancer = 0

diagnosis_date = 0
end_treatment_date = 0

if st.button("Predict Survival"):
    input_data = [
        age,
        encoders["gender"].transform([gender])[0],
        encoders["country"].transform([country])[0],
        diagnosis_date,
        encoders["cancer_stage"].transform([stage])[0],
        encoders["family_history"].transform([family_history])[0],
        encoders["smoking_status"].transform([smoking])[0],
        bmi,
        chol,
        hypertension,
        asthma,
        cirrhosis,
        other_cancer,
        encoders["treatment_type"].transform([treatment])[0],
        end_treatment_date
    ]

    X = scaler.transform([input_data])
    prediction = model.predict(X)[0]

    if prediction == 1:
        st.success("Patient is likely to **SURVIVE**")
    else:
        st.error("Patient is **NOT likely to survive**")
