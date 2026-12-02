import pandas as pd
from pathlib import Path
from src.utils.helpers import setup_logger
from src.config.settings import config

logger = setup_logger(__name__)

def load_raw_data() -> pd.DataFrame:
    """
    Load the raw E-commerce sessions dataset from the dataset directory.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    path = project_root / config["paths"]["raw_data_path"]
    
    if not path.exists():
        logger.error(f"Dataset file not found at: {path.resolve()}")
        raise FileNotFoundError(f"Data file missing at specified path: {path.resolve()}")
        
    logger.info(f"Loading raw session data from: {path}")
    df = pd.read_csv(path)
    logger.info(f"Successfully loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    
    return df

if __name__ == "__main__":
    df = load_raw_data()
    print(df.head())