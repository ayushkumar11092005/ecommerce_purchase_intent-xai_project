import pandas as pd
from pathlib import Path
import joblib
import shap

from src.data.loader import load_raw_data
from src.preprocessing.preprocessing import clean_data
from src.features.build_features import engineer_features
from src.utils.helpers import setup_logger

logger = setup_logger(__name__)

def run_xai():
    logger.info("Starting XAI (SHAP) evaluation process...")
    
    # 1. Load data and model
    df = load_raw_data()
    df = clean_data(df)
    df = engineer_features(df)
    
    target_col = "Revenue"
    if target_col not in df.columns:
        target_col = df.columns[-1]
        
    X = df.drop(columns=[target_col])
    X = X.select_dtypes(include=['number'])
    
    model_path = Path("models/model.pkl")
    if not model_path.exists():
        print("Model not found! Please run modeling.py first.")
        return
        
    model = joblib.load(model_path)
    
    # 2. Compute SHAP values
    logger.info("Computing SHAP explainer values...")
    # Using a sample of data for faster explanation if dataset is large
    X_sample = X.sample(n=min(100, len(X)), random_state=42)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    print("\n--- XAI Summary ---")
    print("SHAP explainer computed successfully for sample data.")
    print(f"Features analyzed: {list(X.columns)}")

if __name__ == "__main__":
    run_xai()