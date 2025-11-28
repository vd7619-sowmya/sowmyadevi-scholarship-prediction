import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from utils import load_config, load_preprocess, load_model_by_config, predict_proba

st.set_page_config(page_title="Scholarship Prediction System", layout="centered")

st.title("Scholarship Prediction System")
st.caption("As per Thesis: ML models (LR, DT, RF, NN) with preprocessing and evaluation")

# Sidebar: info
st.sidebar.header("About")
st.sidebar.write(
    "This app predicts scholarship eligibility based on academic, financial, and activity details. "
    "The underlying model and preprocessing were trained from the project dataset."
)

# Inputs
st.subheader("Enter Student Details")

col1, col2 = st.columns(2)
with col1:
    gpa = st.number_input("GPA (0-10)", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
    ssc = st.number_input("SSC (10th) Percentage", min_value=0.0, max_value=100.0, value=80.0, step=0.5)
    hsc = st.number_input("HSC (12th) Percentage", min_value=0.0, max_value=100.0, value=78.0, step=0.5)
    attendance = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=85.0, step=0.5)
    income = st.number_input("Family Income (LPA)", min_value=0.0, max_value=50.0, value=5.0, step=0.1)
with col2:
    activities = st.slider("Extracurricular Score", 0, 10, 5, step=1)
    recommendation = st.slider("Recommendation Score", 0, 10, 7, step=1)
    gender = st.selectbox("Gender", ["Male", "Female"])
    urban_rural = st.selectbox("Urban/Rural", ["Urban", "Rural"])
    state = st.selectbox("State", ["AP", "TS", "TN", "KA", "MH", "KL", "DEL", "GJ", "RJ", "UP"])

if st.button("Predict"):
    input_df = pd.DataFrame([{
        "GPA": gpa,
        "SSC_Percentage": ssc,
        "HSC_Percentage": hsc,
        "Attendance": attendance,
        "Family_Income_LPA": income,
        "Extracurricular_Score": activities,
        "Recommendation_Score": recommendation,
        "Gender": gender,
        "Urban_Rural": urban_rural,
        "State": state
    }])

    cfg = load_config()
    pre = load_preprocess()
    model, model_kind = load_model_by_config(cfg)

    X = pre.transform(input_df)
    if hasattr(X, "toarray"):
        X_eval = X.toarray()
    else:
        X_eval = X

    proba = predict_proba(model, model_kind, X_eval)[:, 1]
    pred = (proba >= 0.5).astype(int)[0]

    st.success(f"Prediction: {'Eligible' if pred == 1 else 'Not Eligible'}")
    st.write(f"Probability of Scholarship: {float(proba[0]):.2%}")

    # Show which model is being used
    st.caption(f"Model in use: **{cfg['best_model']['name']}** | "
               f"Accuracy: {cfg['best_model']['metrics'].get('accuracy', 'N/A'):.3f} | "
               f"ROC-AUC: {cfg['best_model']['metrics'].get('roc_auc', 'N/A'):.3f}")