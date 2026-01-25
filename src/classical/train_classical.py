import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import sys

# Add parent directory (src) to system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import load_data, clean_data
from preprocessing import get_preprocessor
from classical_model import build_model

def main():
    print("Loading data...")
    try:
        df = load_data('data/crop_yield.csv')
        df = clean_data(df)
    except FileNotFoundError as e:
        print(e)
        return

    # Separate Target and Features
    X = df.drop('Yield', axis=1)
    y = df['Yield']

    print(f"Data shape: {df.shape}")
    print("Columns:", df.columns.tolist())

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Build model
    preprocessor = get_preprocessor()
    model = build_model(preprocessor)

    # Train
    print("Training Gradient Boosting Model...")
    model.fit(X_train, y_train)

    # Predict
    print("Evaluating...")
    y_pred = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Performance:")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")

    # Save model
    if not os.path.exists('models'):
        os.makedirs('models')
    
    joblib.dump(model, 'models/classical_model.pkl')
    print("\nModel saved to models/classical_model.pkl")

if __name__ == "__main__":
    main()
