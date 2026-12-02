import pandas as pd
import numpy as np
from src.utils.helpers import setup_logger

logger = setup_logger(__name__)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic data cleaning: handle missing values, drop duplicates, etc.
    """
    logger.info("Starting data cleaning process...")
    
    # Drop duplicate rows if any
    initial_shape = df.shape
    df = df.drop_duplicates()
    logger.info(f"Dropped {initial_shape[0] - df.shape[0]} duplicate rows.")
    
    # Safely handle missing values based on column data type
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            # Fill numeric columns with median
            df[col] = df[col].fillna(df[col].median())
        else:
            # Fill categorical/text columns with "Unknown"
            df[col] = df[col].fillna("Unknown")
            
    logger.info("Data cleaning completed successfully.")
    return df