import streamlit as st
import pandas as pd
import joblib


model= joblib.load("fraud_detection_pipeline.pkl")

st.title("Fraud Detection Prediction App")

st.markdown("Please enter the transaction details and use the predict button")

st.divider()

transaction_type = st.selectbox("transaction Type",["PAYMENT","TRANSFER","CASH_OUT","DEPOSIT"])
amount = st.number_input("AMOUNT",min_value=0.0,value=1000.0)
oldbalanceOrg = st.number_input("Oldbalance (Sender)",min_value=0.0, value=1000.0)
newbalanceOrig = st.number_input("Newbalance (Sender)",min_value=0.0, value=9000.0)
oldbalanceDest = st.number_input("Oldbalance (Receiver)",min_value=0.0, value=0.0)
newbalanceDest = st.number_input("Newbalance (Receiver)",min_value=0.0, value=0.0)

if st.button("Predict Fraud"):
    input_data = pd.DataFrame({
        "type": [transaction_type],
        "amount": [amount],
        "oldbalanceOrg": [oldbalanceOrg],
        "newbalanceOrig": [newbalanceOrig],
        "oldbalanceDest": [oldbalanceDest],
        "newbalanceDest": [newbalanceDest]
    })
    
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)
    
    if prediction[0] == 1:
        st.error("⚠️ This transaction is likely FRAUDULENT")
    else:
        st.success("✅ This transaction appears to be LEGITIMATE")
    
    st.info(f"Fraud Probability: {probability[0][1]:.2%}") 
