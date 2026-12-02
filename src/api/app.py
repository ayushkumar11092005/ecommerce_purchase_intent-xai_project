from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

from src.config.settings import config
from src.utils.helpers import setup_logger
from src.explain.explainer import ModelExplainer

logger = setup_logger(__name__)

app = FastAPI(
    title="E-commerce Purchase Intent & XAI API",
    description="API for predicting customer purchase intent and providing explainability using SHAP.",
    version="1.0.0"
)

# Load trained model on startup
model_path = Path(config["paths"]["model_output_path"]) / "model.pkl"
model = None

@app.on_event("startup")
def load_model():
    global model
    if model_path.exists():
        model = joblib.load(model_path)
        logger.info("Model loaded successfully into FastAPI app.")
    else:
        logger.error(f"Model file not found at {model_path}!")

# Define Pydantic model for request body (adjust fields based on your dataset)
class PredictionRequest(BaseModel):
    data: dict  # Dictionary of feature-value pairs for a customer session

@app.get("/")
def home():
    return {"message": "Welcome to the E-commerce Purchase Intent & XAI API! Use /docs for Swagger UI."}

@app.post("/predict")
def predict_intent(payload: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=500, status_log="Model is not loaded.")
    
    try:
        # Convert input dictionary to DataFrame
        input_df = pd.DataFrame([payload.data])
        
        # Make prediction
        prediction = model.predict(input_df)
        probability = model.predict_proba(input_df)[0].tolist()
        
        pred_label = int(prediction[0])
        
        return {
            "prediction": pred_label,
            "purchase_intent": "Yes" if pred_label == 1 else "No",
            "probabilities": {
                "no_purchase": probability[0],
                "purchase": probability[1]
            }
        }
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=400, status_log=str(e))

@app.get("/explain")
def get_model_explanation():
    try:
        explainer = ModelExplainer()
        _, shap_values, X_sample = explainer.get_shap_values(sample_size=5)
        
        return {
            "message": "SHAP summary computed successfully.",
            "sample_records_evaluated": len(X_sample),
            "features": list(X_sample.columns)
        }
    except Exception as e:
        logger.error(f"Error generating explanation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))