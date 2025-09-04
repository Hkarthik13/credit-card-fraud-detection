import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import re

# Set page title
st.title("Credit Card Fraud Detection")

# Load and preprocess dataset
@st.cache_data
def load_data():
    try:
        df = pd.read_excel("creditcard.xlsx")
        # Extract hour from Time (seconds to hour of day)
        df['Hour'] = (df['Time'] % 86400) // 3600
        # Select features and target
        features = ['V1', 'V2', 'V3', 'Amount', 'Hour']
        X = df[features]
        y = df['Class']
        return X, y
    except FileNotFoundError:
        st.error("Error: creditcard.xlsx not found. Please ensure the file is in the same directory.")
        return None, None
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        return None, None

# Train model
@st.cache_resource
def train_model(X, y):
    try:
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        # Train Random Forest with class weights
        model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        model.fit(X_train_scaled, y_train)
        print("Model trained successfully")
        return model, scaler
    except Exception as e:
        print(f"Error training model: {str(e)}")
        return None, None

# Load data and train model
X, y = load_data()
if X is None or y is None:
    st.stop()

model, scaler = train_model(X, y)
if model is None or scaler is None:
    st.error("Failed to train model. Please check console for errors.")
    st.stop()

# Input form
st.header("Enter Transaction Details")
with st.form("fraud_form"):
    card_number = st.text_input("Credit Card Number (16 digits, optional hyphens)", placeholder="1234-5678-9012-3456", max_chars=19)
    amount = st.number_input("Transaction Amount ($)", min_value=0.0, step=0.01, value=50.0)
    hour = st.number_input("Hour of Transaction (0-23)", min_value=0, max_value=23, step=1, value=12)
    v1 = st.number_input("V1 (Transaction Feature 1)", min_value=-5.63, max_value=1.49, step=0.01, value=0.0)
    v2 = st.number_input("V2 (Transaction Feature 2)", min_value=-5.45, max_value=3.01, step=0.01, value=0.0)
    v3 = st.number_input("V3 (Transaction Feature 3)", min_value=-3.58, max_value=3.38, step=0.01, value=0.0)
    submit_button = st.form_submit_button("Predict")

    # Validate inputs
    card_regex = r"^\d{16}$|^\d{4}-?\d{4}-?\d{4}-?\d{4}$"
    is_card_valid = bool(re.match(card_regex, card_number.replace("-", "")))
    if not is_card_valid and card_number:
        st.error("Invalid card number (16 digits, optional hyphens)")
    if submit_button and not is_card_valid and card_number:
        st.stop()

    # Predict fraud
    if submit_button:
        try:
            # Prepare input data
            input_data = np.array([[v1, v2, v3, amount, hour]])
            input_scaled = scaler.transform(input_data)
            # Predict
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            fraud_prob = probability[1]  # Probability of fraud (Class=1)

            # Log prediction
            print(f"Input: V1={v1}, V2={v2}, V3={v3}, Amount={amount}, Hour={hour}")
            print(f"Prediction: {prediction}, Fraud Probability: {fraud_prob}")

            # Display result
            st.header("Prediction Result")
            if prediction == 1:
                st.markdown(f"<h3 style='color: red;'>Fraudulent Transaction Detected! (Probability: {fraud_prob:.2f})</h3>", unsafe_allow_html=True)
            else:
                st.markdown(f"<h3 style='color: green;'>Transaction is Legitimate (Probability of Fraud: {fraud_prob:.2f})</h3>", unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")
            print(f"Prediction error: {str(e)}")