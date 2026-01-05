import streamlit as st
import joblib
import os

# Page config
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")

st.title("📩 SMS Spam Detection App")
st.write("Enter a message and check whether it is **Spam or Not Spam**")

# Safe paths (VERY IMPORTANT)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

# Load model & vectorizer safely
try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    st.success("✅ Model loaded successfully")
except Exception as e:
    st.error(f"❌ Error loading model files: {e}")
    st.stop()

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
