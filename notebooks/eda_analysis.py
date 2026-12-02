import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.data.loader import load_raw_data
from src.preprocessing.preprocessing import clean_data
from src.utils.helpers import setup_logger

logger = setup_logger(__name__)

def run_eda():
    logger.info("Starting Exploratory Data Analysis (EDA)...")
    
    # 1. Load and clean data
    df = load_raw_data()
    df = clean_data(df)
    
    print("--- Dataset Shape ---")
    print(df.shape)
    
    print("\n--- Dataset Info ---")
    print(df.info())
    
    print("\n--- Missing Values Summary ---")
    print(df.isnull().sum())
    
    print("\n--- Statistical Summary ---")
    print(df.describe())
    
    # 2. Create visualizations directory if not exists
    viz_dir = Path("notebooks/visualizations")
    viz_dir.mkdir(parents=True, exist_ok=True)
    
    # 3. Target Distribution Plot (Assuming target column exists)
    target_col = "Revenue" # Adjust if your target column name is different
    if target_col in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(x=target_col, data=df, palette="Set2")
        plt.title("Target Distribution (Purchase Intent)")
        plt.savefig(viz_dir / "target_distribution.png")
        plt.close()
        print(f"\nSaved target distribution plot to {viz_dir / 'target_distribution.png'}")

    logger.info("EDA completed successfully.")

if __name__ == "__main__":
    run_eda()