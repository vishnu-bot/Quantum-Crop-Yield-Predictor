import pandas as pd
import os

def load_data(filepath='data/crop_yield.csv'):
    """
    Loads the crop yield dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Strip whitespace from column names just in case
    df.columns = df.columns.str.strip()
    
    return df

def clean_data(df):
    """
    Cleans the data:
    - Drops 'Production' to prevent target leakage.
    - Drops rows with missing values.
    """
    # Drop Production column if it exists
    if 'Production' in df.columns:
        df = df.drop(columns=['Production'])
    
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Drop rows with NaN values (or simple imputation could be done)
    df = df.dropna()
    
    return df
