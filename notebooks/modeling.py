import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

from src.data.loader import load_raw_data
from src.preprocessing.preprocessing import clean_data
from src.features.build_features import engineer_features
from src.utils.helpers import setup_logger

logger = setup_logger(__name__)

def run_modeling():
    logger.info("Starting model training and evaluation process...")
    
    # 1. Load, clean and engineer features
    df = load_raw_data()
    df = clean_data(df)
    df = engineer_features(df)
    
    # 2. Define features and target
    target_col = "Revenue"
    if target_col not in df.columns:
        target_col = df.columns[-1]
        
    X = df.drop(columns=[target_col])
    X = X.select_dtypes(include=['number'])
    y = df[target_col]
    
    # 3. Train-test split (Removed stratify to prevent class member errors)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train Model
    logger.info("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 5. Evaluate Model
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- Model Evaluation ---")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    
    # 6. Save Model Artifacts
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "model.pkl")
    print(f"\nModel saved successfully to {models_dir / 'model.pkl'}")

if __name__ == "__main__":
    run_modeling()