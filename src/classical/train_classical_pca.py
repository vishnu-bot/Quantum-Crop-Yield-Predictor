import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
import joblib
import os
import sys

# Add parent directory (src) to system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import load_data, clean_data
# We load the PRE-TRAINED PCA and PREPROCESSOR from the Quantum run
# This ensures we use the EXACT same 8 features the Quantum model saw.

def train_classical_pca():
    print("--- CONTROL EXPERIMENT: Classical Model on PCA Data ---")
    
    # 1. Load Data
    try:
        df = load_data('data/crop_yield.csv')
        df = clean_data(df)
    except FileNotFoundError:
        return

    X = df.drop('Yield', axis=1)
    y = df['Yield']

    # 2. Load Artifacts
    if not os.path.exists('models/preprocessor.pkl') or not os.path.exists('models/pca.pkl'):
        print("Error: Run train_quantum.py first to generate PCA models.")
        return

    preprocessor = joblib.load('models/preprocessor.pkl')
    pca = joblib.load('models/pca.pkl')

    # 3. Transform Data exactly like the Quantum pipeline
    print("Transforming data to 8 PCA components...")
    X_processed = preprocessor.transform(X)
    X_reduced = pca.transform(X_processed) # This reduces it to 8 dims

    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=42)

    # 5. Train Classical Model (Gradient Boosting) on this REDUCED data
    print("Training Gradient Boosting on 8 features...")
    model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print("\nClassical Model (PCA-8) Performance:")
    print(f"R2 Score: {r2:.4f}")
    print(f"MSE: {mse:.4f}")
    
    return r2

if __name__ == "__main__":
    train_classical_pca()
