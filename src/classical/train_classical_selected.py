"""
Model 2: Classical ML on Selected Features.

Trains a Gradient Boosting Regressor on the same Top 8 features
that the Hybrid Quantum model uses. This provides a fair 
"apples-to-apples" comparison between Classical and Quantum ML
on the same feature set.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
import joblib
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_loader import load_data, clean_data
from preprocessing import get_preprocessor


def get_top_features_indices(preprocessor):
    """
    Returns indices of Top 8 most important features 
    (from Classical Model feature importance analysis).
    """
    num_features = ['Crop_Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
    
    cat_transformer = preprocessor.named_transformers_['cat']
    ohe = cat_transformer.named_steps['onehot']
    cat_features = ohe.get_feature_names_out(['Crop', 'Season', 'State'])
    
    all_features = np.concatenate([num_features, cat_features])
    
    target_features = [
        'Crop_Coconut', 'Area', 'State_Karnataka', 'Annual_Rainfall',
        'Fertilizer', 'Crop_Year', 'State_West Bengal', 'State_Assam'
    ]
    
    indices = []
    print("\nMapping Top Features to Indices:")
    for target in target_features:
        for i, feature in enumerate(all_features):
            if target.strip() == feature.strip():
                indices.append(i)
                print(f"  [{i}] {feature}")
                break
    
    return indices


def train_classical_selected():
    print("=" * 60)
    print("MODEL 2: Classical ML (Selected Features)")
    print("=" * 60)
    
    # 1. Load Data
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    
    X = df.drop('Yield', axis=1)
    y = df['Yield']
    
    # 2. Preprocess
    print("Preprocessing data...")
    preprocessor = get_preprocessor()
    X_processed = preprocessor.fit_transform(X)
    
    # 3. Select Top 8 Features
    indices = get_top_features_indices(preprocessor)
    if len(indices) < 8:
        print("Error: Could not find all top features. Aborting.")
        return
    
    X_selected = X_processed[:, indices]
    print(f"Using {len(indices)} selected features.")
    
    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42
    )
    
    # 5. Train
    print("Training Gradient Boosting on selected features...")
    model = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
    )
    model.fit(X_train, y_train)
    
    # 6. Evaluate
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print(f"\nClassical (Selected Features) Performance:")
    print(f"  R2 Score: {r2:.4f}")
    print(f"  MAE:      {mae:.4f}")
    print(f"  MSE:      {mse:.4f}")
    
    # 7. Save
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/classical_selected_model.pkl')
    print("Model saved to models/classical_selected_model.pkl")
    
    return r2, mae, mse


if __name__ == "__main__":
    train_classical_selected()
