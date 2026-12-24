import pandas as pd
import streamlit as st
from predict import load_pipeline, predict_dataframe

st.set_page_config(page_title="Loan Approval Predictor", layout="centered")
st.title("Loan Approval Predictor")
st.caption("Leakage-safe scikit-learn Pipeline with input validation")

try:
    pipe = load_pipeline()
except FileNotFoundError:
    st.error("Model artifact not found. Run `python train.py` first.")
    st.stop()

tab_single, tab_batch = st.tabs(["Single Prediction", "Batch CSV Upload"])

with tab_single:
    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input("Monthly Income (PKR)", min_value=-1000.0, value=120000.0, step=5000.0)
        loan_amount = st.number_input("Loan Amount (PKR)", min_value=-1000.0, value=300000.0, step=10000.0)
        credit_score = st.number_input("Credit Score (300-850)", min_value=0.0, max_value=1000.0, value=680.0, step=10.0)
    with col2:
        employment_type = st.selectbox("Employment Type", ["salaried", "self_employed", "contract"])
        city = st.selectbox("City", ["Karachi", "Lahore", "Islamabad"])

    if st.button("Predict"):
        row = pd.DataFrame([{
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "employment_type": employment_type,
            "city": city,
        }])
        try:
            res = predict_dataframe(row, pipe=pipe)
            prob = res.loc[0, "approval_probability"]
            pred = res.loc[0, "predicted_approved"]
            label = "Approved" if pred == 1 else "Rejected"
            st.success(f"Decision: **{label}** (Probability: **{prob:.1%}**)")
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")

with tab_batch:
    st.write("Upload a CSV with columns: `income`, `loan_amount`, `credit_score`, `employment_type`, `city`.")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        try:
            df_out = predict_dataframe(df_in, pipe=pipe)
            st.dataframe(df_out)
            st.download_button(
                "Download Predictions CSV",
                df_out.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
