import streamlit as st
import pickle
import pandas as pd

st.set_page_config(
    page_title="Textile Usability Predictor",
    page_icon="🧵",
    layout="wide"
)

# Load pre-trained model package if available
try:
    with open("textile_usability_model.pkl", "rb") as file:
        package = pickle.load(file)
    model = package["model"]
    encoders = package["encoders"]
    feature_columns = package["feature_columns"]
except FileNotFoundError:
    st.warning("Model package 'textile_usability_model.pkl' not found. Please train/save the model first.")
    st.stop()

st.title("🧵 Textile Product Usability Prediction")
st.write("An AI-based system to predict textile product usability using Machine Learning.")

st.divider()
st.subheader("Enter Textile Product Details")

user_data = {}
with st.form("prediction_form"):
    for col in feature_columns:
        if col in package.get("categorical_features", []):
            options = package["categorical_options"][col]
            user_data[col] = st.selectbox(col, options=options)
        else:
            default = package["numeric_defaults"].get(col, 0)
            user_data[col] = st.number_input(col, value=float(default))
            
    submitted = st.form_submit_button("Predict Usability", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([user_data])
    for col in package["categorical_features"]:
        input_df[col] = encoders[col].transform(input_df[col].astype(str))
    
    input_df = input_df[feature_columns]
    prediction = model.predict(input_df)[0]
    
    st.divider()
    st.subheader("Prediction Result")
    st.success(f"Predicted Usability Class: {prediction}")
    
    descriptions = {1: "Very Poor", 2: "Poor", 3: "Average", 4: "Good", 5: "Excellent"}
    st.write("Predicted Condition:", descriptions.get(int(prediction), "Unknown"))

# Code to trigger automatic download of the created file
from google.colab import files
files.download('app.py')
