
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/churn_model.pkl")

st.title("FinGuard AI")
st.subheader("Customer Churn Prediction")

st.write("Enter customer details to predict churn.")


age = st.number_input("Age", min_value=18, max_value=100, value=30)
tenure = st.number_input("Tenure (months)", min_value=0, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
support_calls = st.number_input("Support Calls", min_value=0, value=2)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

if st.button("Predict Churn"):
    input_data = pd.DataFrame([{
        "age": age,
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "support_calls": support_calls,
        "contract": contract
    }])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("Customer may leave (High Churn Risk)")
    else:
        st.success("Customer is likely to stay (Low Churn Risk)")

