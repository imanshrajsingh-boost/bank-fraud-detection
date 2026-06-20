import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Page Setup
st.set_page_config(page_title="Bank Fraud Detection", page_icon="🏦", layout="centered")
st.title("🏦 Bank Transaction Fraud Detection App")
st.write("Enter the transaction details below to predict the probability of fraud.")

# 1. Now Load the Model and Columns
@st.cache_resource
def load_assets():
    with open('xgb_fraud_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model_columns.pkl', 'rb') as f:
        model_columns = pickle.load(f)
    return model, model_columns

try:
    model, model_columns = load_assets()
except FileNotFoundError:
    st.error("Error: 'xgb_fraud_model.pkl' or 'model_columns.pkl' not found. Please upload them to the project directory.")
    st.stop()

# 2. User Input Form
st.header("📊 Transaction Details")

col1, col2 = st.columns(2)

with col1:
    transaction_amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0)
    account_balance = st.number_input("Account Balance ($)", min_value=0.0, value=5000.0)
    customer_age = st.number_input("Customer Age", min_value=18, max_value=100, value=35)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=700)
    hour_of_day = st.slider("Hour of Day", 0, 23, 12)

with col2:
    distance_from_home_km = st.number_input("Distance from Home (km)", min_value=0.0, value=15.0)
    time_since_last_txn_hrs = st.number_input("Time Since Last Transaction (hrs)", min_value=0.0, value=5.0)
    failed_attempts = st.selectbox("Failed PIN/Password Attempts", [0, 1, 2, 3, 4, 5], index=0)
    is_weekend = st.selectbox("Is Weekend?", ["No", "Yes"])
    is_night_transaction = st.selectbox("Is Night Transaction?", ["No", "Yes"])

st.subheader("🌐 Contextual Categories")
col3, col4 = st.columns(2)

with col3:
    country = st.selectbox("Country", ["USA", "UK", "Canada", "France", "Mexico", "Germany", "India", "Australia", "Brazil", "Japan"])
    payment_method = st.selectbox("Payment Method", ["Bank Transfer", "Cheque", "Crypto", "Debit Card", "Credit Card"])

with col4:
    merchant_category = st.selectbox("Merchant Category", ["Grocery", "Healthcare", "Utilities", "Clothing", "Crypto Exchange", "Electronics", "Entertainment"])
    device_type = st.selectbox("Device Type", ["POS Terminal", "Desktop", "Mobile", "ATM", "Tablet"])

# 3. Process the  Inputs and Match with 66 Encoded Columns
if st.button("🔍 Predict Fraud Risk", type="primary"):
    
    # make raw dictonary of input data
    input_data = {
        'hour_of_day': hour_of_day,
        'is_weekend': 1 if is_weekend == "Yes" else 0,
        'is_night_transaction': 1 if is_night_transaction == "Yes" else 0,
        'customer_age': customer_age,
        'credit_score': credit_score,
        'account_balance': account_balance,
        'transaction_amount': transaction_amount,
        'distance_from_home_km': distance_from_home_km,
        'time_since_last_txn_hrs': time_since_last_txn_hrs,
        'failed_attempts': failed_attempts,
        'country': country,
        'merchant_category': merchant_category,
        'payment_method': payment_method,
        'device_type': device_type,
        # Default fillers for remaining simple features if any
        'account_age_years': 5.0,
        'transaction_freq_monthly': 20,
        'is_international': 0,
        'pin_changed_recently': 0
    }
    #Convert the input data in dataframe than transform it in one -hot encode

    input_df = pd.DataFrame([input_data])
    input_encoded = pd.get_dummies(input_df)
    
    
    final_features = pd.DataFrame(0, index=[0], columns=model_columns)
    for col in input_encoded.columns:
        if col in final_features.columns:
            final_features[col] = input_encoded[col]
            
   
    prediction_proba = model.predict_proba(final_features)[0][1]
    prediction = model.predict(final_features)[0]
    
    st.write("---")
    # Result UI Display
    if prediction_proba > 0.5:
        st.error(f"🚨 **High Risk Transaction!** (Fraud Probability: {prediction_proba*100:.2f}%)")
        st.warning("This transaction displays patterns consistent with financial fraud.")
    else:
        st.success(f"✅ **Safe Transaction** (Fraud Probability: {prediction_proba*100:.2f}%)")
        st.info("The transaction seems legitimate based on the input features.")