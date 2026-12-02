import pandas as pd
from src.utils.helpers import setup_logger

logger = setup_logger(__name__)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features, aggregations, or transformations for purchase intent.
    """
    logger.info("Starting feature engineering...")
    
    # Example feature engineering steps (adjust based on your dataset columns if needed)
    # If there are page views or duration columns, we can create ratios or totals.
    # Here we add a general interaction placeholder or structural transformation.
    
    if 'Administrative' in df.columns and 'Informational' in df.columns:
        df['Total_Page_Activity'] = df['Administrative'] + df['Informational']
        logger.info("Created feature: Total_Page_Activity")
        
    logger.info(f"Feature engineering completed. Final feature shape: {df.shape}")
    return df