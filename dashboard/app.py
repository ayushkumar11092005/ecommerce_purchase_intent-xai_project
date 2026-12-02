import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from src.features.build_features import engineer_features

# Page configuration
st.set_page_config(
    page_title="E-Commerce Purchase Intent Dashboard",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 E-Commerce Purchase Intent Prediction with XAI")
st.write("This dashboard predicts whether an e-commerce session will result in a purchase based on user behavior and session metrics.")

# Load trained model
@st.cache_resource
def load_model():
    model_path = Path("models/model.pkl")
    if model_path.exists():
        return joblib.load(model_path)
    return None

model = load_model()

if model is None:
    st.warning("⚠️ Trained model not found! Please run `python notebooks/modeling.py` first to generate the model.")
else:
    st.sidebar.header("Session Input Features")
    
    admin = st.sidebar.slider("Administrative Pages", 0, 30, 2)
    admin_duration = st.sidebar.number_input("Administrative Duration", 0.0, 1000.0, 25.0)
    
    info = st.sidebar.slider("Informational Pages", 0, 24, 0)
    info_duration = st.sidebar.number_input("Informational Duration", 0.0, 1000.0, 0.0)
    
    product = st.sidebar.slider("Product Related Pages", 0, 700, 15)
    product_duration = st.sidebar.number_input("Product Related Duration", 0.0, 60000.0, 400.0)
    
    bounce_rates = st.sidebar.slider("Bounce Rates", 0.0, 0.2, 0.01)
    exit_rates = st.sidebar.slider("Exit Rates", 0.0, 0.2, 0.02)
    page_values = st.sidebar.number_input("Page Values", 0.0, 400.0, 15.0)
    
    # Prepare input dataframe
    input_data = pd.DataFrame({
        'Administrative': [admin],
        'Administrative_Duration': [admin_duration],
        'Informational': [info],
        'Informational_Duration': [info_duration],
        'ProductRelated': [product],
        'ProductRelated_Duration': [product_duration],
        'BounceRates': [bounce_rates],
        'ExitRates': [exit_rates],
        'PageValues': [page_values],
        'SpecialDay': [0.0],
        'OperatingSystems': [1],
        'Browser': [2],
        'Region': [1],
        'TrafficType': [2]
    })
    
    # Apply feature engineering so engineered features match training time
    try:
        input_data = engineer_features(input_data)
    except Exception as e:
        pass

    st.subheader("📊 Session Input Summary")
    st.dataframe(input_data)
    
    if st.button("Predict Purchase Intent", type="primary"):
        expected_features = model.feature_names_in_ if hasattr(model, "feature_names_in_") else input_data.columns
        for col in expected_features:
            if col not in input_data.columns:
                input_data[col] = 0.0
        input_data = input_data[expected_features]
        
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1] if hasattr(model, "predict_proba") else None
        
        st.markdown("---")
        st.subheader("🎯 Prediction Results")
        if prediction == 1:
            st.success(f"✅ **High Purchase Intent Detected!** (Probability: {probability:.2f})" if probability is not None else "✅ **High Purchase Intent Detected!**")
        else:
            st.info(f"ℹ️ **Low Purchase Intent / No Purchase** (Probability of purchase: {probability:.2f})" if probability is not None else "ℹ️ **Low Purchase Intent / No Purchase**")