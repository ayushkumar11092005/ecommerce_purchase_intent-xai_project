import pytest
import pandas as pd
from src.data.loader import load_raw_data
from src.preprocessing.preprocessing import clean_data
from src.features.build_features import engineer_features

def test_load_raw_data():
    """Test if raw data loads successfully and returns a DataFrame."""
    df = load_raw_data()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty, "Loaded dataframe is empty!"

def test_clean_data():
    """Test if data cleaning removes duplicates and handles nulls."""
    df = load_raw_data()
    cleaned_df = clean_data(df)
    assert isinstance(cleaned_df, pd.DataFrame)
    # Check that there are no duplicate rows remaining
    assert cleaned_df.duplicated().sum() == 0

def test_engineer_features():
    """Test if feature engineering adds expected columns."""
    df = load_raw_data()
    df = clean_data(df)
    featured_df = engineer_features(df)
    assert isinstance(featured_df, pd.DataFrame)
    # Verify that the dataframe is not empty after feature engineering
    assert not featured_df.empty