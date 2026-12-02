import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path

from src.utils.helpers import setup_logger, ensure_directory
from src.config.settings import config
from src.data.loader import load_raw_data
from src.preprocessing.preprocessing import clean_data  # यहाँ सही फाइल नाम से इम्पोर्ट किया है
from src.features.build_features import engineer_features

logger = setup_logger(__name__)

def train_pipeline():
    """
    End-to-end training pipeline: Load -> Clean -> Engineer -> Train -> Save Model
    """
    logger.info("Starting model training pipeline...")
    
    # 1. Load Data
    df = load_raw_data()
    
    # 2. Preprocess Data
    df = clean_data(df)
    
    # 3. Feature Engineering
    df = engineer_features(df)
    
    # 4. Split Features and Target
    target_col = config["target_column"]
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset!")
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Handle categorical variables for simple modeling if any remain
    X = pd.get_dummies(X, drop_first=True)
    
    # 5. Train Test Split
    test_size = config["test_size"]
    random_state = config["random_state"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # 6. Initialize and Train Model
    params = config["model_params"]
    logger.info(f"Training Random Forest model with params: {params}")
    model = RandomForestClassifier(
        n_estimators=params.get("n_estimators", 100),
        max_depth=params.get("max_depth", 6),
        random_state=random_state
    )
    
    model.fit(X_train, y_train)
    
    # 7. Evaluate Model
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    logger.info(f"Model Training Accuracy: {acc * 100:.2f}%")
    logger.info("\nClassification Report:\n" + classification_report(y_test, predictions))
    
    # 8. Save Model
    output_dir = ensure_directory(config["paths"]["model_output_path"])
    model_path = output_dir / "model.pkl"
    joblib.dump(model, model_path)
    logger.info(f"Model successfully saved to: {model_path}")

if __name__ == "__main__":
    train_pipeline()