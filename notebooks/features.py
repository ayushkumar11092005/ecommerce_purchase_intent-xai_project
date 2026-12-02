import pandas as pd
from pathlib import Path
from src.data.loader import load_raw_data
from src.preprocessing.preprocessing import clean_data
from src.features.build_features import engineer_features
from src.utils.helpers import setup_logger

logger = setup_logger(__name__)

def run_feature_engineering():
    logger.info("Starting feature engineering process...")
    
    # 1. Load and clean data
    df = load_raw_data()
    df = clean_data(df)
    
    # 2. Apply feature engineering
    df_featured = engineer_features(df)
    
    print("--- Featured Dataset Shape ---")
    print(df_featured.shape)
    
    print("\n--- New Features Preview ---")
    print(df_featured.head(5))
    
    # 3. Save processed features
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    df_featured.to_csv(processed_dir / "engineered_data.csv", index=False)
    print(f"\nSaved engineered dataset to {processed_dir / 'engineered_data.csv'}")

if __name__ == "__main__":
    run_feature_engineering()