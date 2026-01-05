import streamlit as st
import joblib
import pandas as pd

# Load model & vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Spam Predictor", page_icon="📩")

st.title("📩 SMS Spam Detection App")
st.write("Enter a message and check whether it is **Spam or Not Spam**")

# User input
user_input = st.text_area("✉️ Enter your message here:")

if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message")
    else:
        data = vectorizer.transform([user_input])
        prediction = model.predict(data)[0]

        if prediction == 1:
            st.error("🚫 This message is **SPAM**")
        else:
            st.success("✅ This message is **NOT SPAM (HAM)**")
