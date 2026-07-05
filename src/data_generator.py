import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, 'data', 'TUANDROMD.csv')

def load_data(file_path=DEFAULT_DATA_PATH):
    """Loads the dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    return pd.read_csv(file_path)

def generate_synthetic_samples(df, n_samples=5, random_state=42):
    """Generates synthetic samples by randomly sampling from the existing dataset."""
    X = df.drop(columns=['Label'])
    # We sample randomly from the dataset to act as "new" incoming data
    synthetic_X = X.sample(n=n_samples, random_state=random_state).copy()
    
    # Optionally flip a few random bits to make it truly "new"
    for col in synthetic_X.columns:
        if np.random.rand() > 0.95:  # 5% chance to flip a feature
            synthetic_X[col] = 1 - synthetic_X[col]
            
    return synthetic_X

if __name__ == "__main__":
    df = load_data()
    print(f"Dataset loaded. Shape: {df.shape}")
    X_new = generate_synthetic_samples(df)
    print(f"Generated {len(X_new)} synthetic samples.")
