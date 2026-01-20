import torch
import joblib
import pandas as pd
import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.quantum_model import HybridQNN

def fix_casing(column, value, model):
    """
    Helper to match input values to the model's expected categories (case-insensitive).
    """
    try:
        # Navigate robustly to the OneHotEncoder within the preprocessor
        # For predict_quantum, we wrap preprocessor in a dummy class, so model.named_steps works
        preprocessor = model.named_steps['preprocessor']
        cat_transformer = preprocessor.named_transformers_['cat']
        ohe = cat_transformer.named_steps['onehot']
        
        categorical_features = ['Crop', 'Season', 'State']
        
        if column in categorical_features:
            idx = categorical_features.index(column)
            valid_options = ohe.categories_[idx]
            
            if value in valid_options:
                return value
            
            lower_map = {str(v).lower(): v for v in valid_options}
            if str(value).lower() in lower_map:
                corrected_value = lower_map[str(value).lower()]
                print(f"  -> Corrected '{value}' to '{corrected_value}'")
                return corrected_value
            
            print(f"Warning: '{value}' not found in known {column}s options.")
    except Exception as e:
        print(f"Warning: Could not validate casing for {column}: {e}")
    
    return value

def predict_quantum_yield(crop, year, season, state, area, rainfall, fertilizer, pesticide):
    """
    Loads the trained Quantum model and predicts yield.
    """
    # 1. Load Artifacts
    if not os.path.exists('models/quantum_model.pth'):
        print("Error: Quantum model not found. Run train_quantum.py first.")
        return

    print("Loading preprocessor and PCA...")
    preprocessor = joblib.load('models/preprocessor.pkl')
    pca = joblib.load('models/pca.pkl')
    
    # 2. Prepare Input
    # We fake a model object for fix_casing to find the categories in the preprocessor
    # The fix_casing function expects an object with 'named_steps'
    # Since we loaded the preprocessor directly, we can wrap it or adapt
    class ModelWrapper:
        def __init__(self, p): self.named_steps = {'preprocessor': p}
    
    wrapper = ModelWrapper(preprocessor)
    
    state = fix_casing('State', state, wrapper)
    crop = fix_casing('Crop', crop, wrapper)
    season = fix_casing('Season', season, wrapper)

    input_data = pd.DataFrame([{
        'Crop': crop,
        'Crop_Year': year,
        'Season': season,
        'State': state,
        'Area': area,
        'Annual_Rainfall': rainfall,
        'Fertilizer': fertilizer,
        'Pesticide': pesticide
    }])
    
    print("\nInput Data:")
    print(input_data)
    
    # 3. Preprocess & PCA
    try:
        processed_data = preprocessor.transform(input_data)
        reduced_data = pca.transform(processed_data)
        
        # 4. Load Model
        n_qubits = 8 # Must match training
        n_layers = 1
        model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
        model.load_state_dict(torch.load('models/quantum_model.pth'))
        model.eval()
        
        # 5. Predict
        input_tensor = torch.tensor(reduced_data, dtype=torch.float32)
        with torch.no_grad():
            prediction = model(input_tensor).item()
            
        return prediction
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None

if __name__ == "__main__":
    # Sample Input
    example_input = {
        'crop': 'rice',
        'year': 2024,
        'season': 'Kharif',
        'state': 'Tamil Nadu',
        'area': 1000.0,            # Hectares
        'rainfall': 2000.0,        # mm
        'fertilizer': 150000.0,    # kg
        'pesticide': 500.0         # kg
    }
    
    print("--- QUANTUM MODEL PREDICTION ---")
    predicted_yield = predict_quantum_yield(**example_input)
    
    if predicted_yield is not None:
        print(f"\n---------------------------------")
        print(f"Quantum Predicted Yield: {predicted_yield:.4f}")
        print(f"---------------------------------")
