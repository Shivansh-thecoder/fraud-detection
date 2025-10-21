import streamlit as st
import requests

st.title("Credit Card Fraud Detector (AdaBoost)")
st.write("Predict if a credit card transaction is fraudulent.")

# Backend API URL
API_URL = st.text_input("Backend API URL", value="http://127.0.0.1:8000/predict")

# Default test features (30 features)
default_features = [
    0.0, 2.5363, 1.3781, -1.3401, 0.4623, 0.2395, 0.0986, 0.3637, 0.0907,
    -0.5515, -0.6178, -0.9913, -0.3111, 1.4681, -0.4704, 0.2079, 0.0257, 0.4039,
    0.2514, -0.0183, 0.2778, -0.1104, 0.0669, 0.1285, -0.1891, 0.1335, -0.0210,
    2000.0, 1.5, -2.0
]

st.write("### Transaction Features")
input_data = st.text_area(
    "Enter 30 transaction feature values (comma-separated) or leave empty to use default test values:",
    value=",".join([str(x) for x in default_features]),
    height=150
)

if st.button("Predict Fraud"):
    try:
        # Convert input to float list
        features = [float(x.strip()) for x in input_data.split(",")]
        
        # Validate feature length
        if len(features) != 30:
            st.error("⚠️ You must enter exactly 30 numeric values!")
        else:
            with st.spinner("Detecting fraud..."):
                res = requests.post(API_URL, json={"features": features}, timeout=300)
                res.raise_for_status()
                result = res.json()
                
                if result["prediction"] == 1:
                    st.error(f"⚠️ Fraudulent Transaction Detected! Probability: {result['probability']*100:.2f}%")
                else:
                    st.success(f"✅ Legitimate Transaction. Fraud Probability: {result['probability']*100:.2f}%")
    except requests.exceptions.RequestException as e:
        st.error(f"Request failed: {e}")
    except ValueError:
        st.error("⚠️ Please enter valid numeric values only.")
    except Exception as e:
        st.error(f"Unexpected error: {e}")

