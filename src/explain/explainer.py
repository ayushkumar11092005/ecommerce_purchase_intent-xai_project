import pandas as pd
import shap
import joblib
from pathlib import Path

from src.utils.helpers import setup_logger
from src.config.settings import config
from src.data.loader import load_raw_data
from src.preprocessing.preprocessing import clean_data
from src.features.build_features import engineer_features

logger = setup_logger(__name__)

class ModelExplainer:
    def __init__(self):
        """
        Initialize the explainer by loading the trained model and preparing data pipeline.
        """
        logger.info("Initializing ModelExplainer...")
        model_path = Path(config["paths"]["model_output_path"]) / "model.pkl"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {model_path}. Please train the model first!")
            
        self.model = joblib.load(model_path)
        logger.info("Trained model loaded successfully for explanations.")

    def prepare_data_for_explanation(self):
        """
        Load and process data exactly as done during training.
        """
        df = load_raw_data()
        df = clean_data(df)
        df = engineer_features(df)
        
        target_col = config["target_column"]
        X = df.drop(columns=[target_col])
        X = pd.get_dummies(X, drop_first=True)
        return X

    def get_shap_values(self, sample_size=100):
        """
        Calculate SHAP values using TreeExplainer for feature importance.
        """
        logger.info("Calculating SHAP values...")
        X = self.prepare_data_for_explanation()
        
        # Take a subset for faster explanation computation if dataset is large
        if len(X) > sample_size:
            X_sample = X.sample(n=sample_size, random_state=config["random_state"])
        else:
            X_sample = X

        # Using TreeExplainer since we used Random Forest
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_sample)
        
        logger.info("SHAP values calculated successfully.")
        return explainer, shap_values, X_sample

if __name__ == "__main__":
    # Test the explainer module directly
    expl = ModelExplainer()
    explainer, shap_values, X_sample = expl.get_shap_values()
    print("SHAP Explainer is ready and working!")