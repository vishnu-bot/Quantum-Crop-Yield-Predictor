import joblib
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def analyze_feature_importance():
    model_path = 'models/classical_model.pkl'
    if not os.path.exists(model_path):
        print("Model not found.")
        return

    print("Loading Classical Model...")
    model = joblib.load(model_path)
    
    # Extract the Regressor and Preprocessor
    regressor = model.named_steps['regressor']
    preprocessor = model.named_steps['preprocessor']
    
    # Get Feature Names
    # Numerical
    num_features = ['Crop_Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
    
    # Categorical (OneHot)
    cat_transformer = preprocessor.named_transformers_['cat']
    ohe = cat_transformer.named_steps['onehot']
    cat_features = ohe.get_feature_names_out(['Crop', 'Season', 'State'])
    
    all_features = np.concatenate([num_features, cat_features])
    
    # Get Importances
    importances = regressor.feature_importances_
    
    # Create DataFrame
    feature_imp = pd.DataFrame({'Feature': all_features, 'Importance': importances})
    feature_imp = feature_imp.sort_values(by='Importance', ascending=False)
    
    print("\n--- Top 10 Features Driving Yield ---")
    print(feature_imp.head(10))
    
    print("\n--- Top 8 Features (for Quantum Model) ---")
    top_8 = feature_imp.head(8)['Feature'].tolist()
    print(top_8)
    
    return top_8

if __name__ == "__main__":
    analyze_feature_importance()
