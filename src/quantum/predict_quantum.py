"""
Quantum Model Prediction Script.

Loads the trained Hybrid Quantum model and makes a yield prediction
for a given set of crop parameters.
"""
import torch
import joblib
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from quantum_model import HybridQNN


def predict_quantum_yield(crop, year, season, state, area, rainfall, fertilizer, pesticide):
    """
    Predicts crop yield using the trained Hybrid Quantum model.
    """
    # 1. Check required files
    required_files = [
        'models/quantum_model_improved.pth',
        'models/feature_indices.pkl',
        'models/scaler_quantum.pkl',
        'models/scaler_y.pkl',
        'models/classical_model.pkl'  # For preprocessor
    ]
    for f in required_files:
        if not os.path.exists(f):
            print(f"Error: {f} not found. Train all models first.")
            return None
    
    # 2. Load artifacts
    indices = joblib.load('models/feature_indices.pkl')
    feature_scaler = joblib.load('models/scaler_quantum.pkl')
    y_scaler = joblib.load('models/scaler_y.pkl')
    
    # Get preprocessor from classical model pipeline
    classical_model = joblib.load('models/classical_model.pkl')
    preprocessor = classical_model.named_steps['preprocessor']
    
    # 3. Fix casing
    cat_transformer = preprocessor.named_transformers_['cat']
    ohe = cat_transformer.named_steps['onehot']
    categorical_features = ['Crop', 'Season', 'State']
    
    for col, val in [('Crop', crop), ('Season', season), ('State', state)]:
        idx = categorical_features.index(col)
        valid = ohe.categories_[idx]
        lower_map = {str(v).lower().strip(): v for v in valid}
        corrected = lower_map.get(str(val).lower().strip(), val)
        if corrected != val:
            print(f"  Corrected '{val}' → '{corrected}'")
        if col == 'Crop': crop = corrected
        elif col == 'Season': season = corrected
        elif col == 'State': state = corrected
    
    # 4. Create DataFrame
    input_data = pd.DataFrame([{
        'Crop': crop, 'Crop_Year': year, 'Season': season, 'State': state,
        'Area': area, 'Annual_Rainfall': rainfall,
        'Fertilizer': fertilizer, 'Pesticide': pesticide
    }])
    
    print(f"\nInput: {crop}, {year}, {season}, {state}")
    
    # 5. Preprocess → Select → Scale
    try:
        X_processed = preprocessor.transform(input_data)
        X_selected = X_processed[:, indices]
        X_scaled = feature_scaler.transform(X_selected)
        
        # 6. Load Model
        n_qubits = len(indices)
        n_layers = 3
        model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
        model.load_state_dict(torch.load('models/quantum_model_improved.pth', weights_only=True))
        model.eval()
        
        # 7. Predict
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        with torch.no_grad():
            pred_scaled = model(X_tensor).numpy()
        
        # Inverse transform to get actual yield
        prediction = y_scaler.inverse_transform(pred_scaled)[0][0]
        return prediction
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None


if __name__ == "__main__":
    example_input = {
        'crop': 'Rice',
        'year': 2024,
        'season': 'Kharif ',
        'state': 'Tamil Nadu',
        'area': 1000.0,
        'rainfall': 2000.0,
        'fertilizer': 150000.0,
        'pesticide': 500.0
    }
    
    print("--- QUANTUM MODEL PREDICTION ---")
    predicted_yield = predict_quantum_yield(**example_input)
    
    if predicted_yield is not None:
        print(f"\n{'='*40}")
        print(f"  Predicted Yield: {predicted_yield:.2f}")
        print(f"{'='*40}")
