"""
Unified Evaluation Script.

Evaluates all 4 models on the same test set and saves results to results/metrics.csv.
Models:
  1. Classical (Full Features)
  2. Classical (Selected Features)
  3. Pure Quantum (PCA)
  4. Hybrid Quantum (Selected Features + Residual)
"""
import torch
import pandas as pd
import numpy as np
import joblib
import os
import sys
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__)))
from data_loader import load_data, clean_data
from preprocessing import get_preprocessor
from quantum.quantum_model import PureQuantumModel, HybridQNN


def evaluate_classical_full():
    """Model 1: Classical ML on all features."""
    print("\n" + "=" * 50)
    print("MODEL 1: Classical (Full Features)")
    print("=" * 50)
    
    model_path = 'models/classical_model.pkl'
    if not os.path.exists(model_path):
        print(f"  Model not found at {model_path}")
        return None
    
    model = joblib.load(model_path)
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    X = df.drop('Yield', axis=1)
    y = df['Yield']
    
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    print(f"  R2:   {r2:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    
    return {'Model': 'Classical (Full)', 'R2': r2, 'MAE': mae, 'MSE': mse, 'RMSE': rmse}


def evaluate_classical_selected():
    """Model 2: Classical ML on selected features."""
    print("\n" + "=" * 50)
    print("MODEL 2: Classical (Selected Features)")
    print("=" * 50)
    
    model_path = 'models/classical_selected_model.pkl'
    if not os.path.exists(model_path):
        print(f"  Model not found at {model_path}")
        return None
    
    model = joblib.load(model_path)
    
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    X = df.drop('Yield', axis=1)
    y = df['Yield']
    
    # Reproduce the same feature selection
    preprocessor = get_preprocessor()
    X_processed = preprocessor.fit_transform(X)
    
    indices = joblib.load('models/feature_indices.pkl')
    X_selected = X_processed[:, indices]
    
    _, X_test, _, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    print(f"  R2:   {r2:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    
    return {'Model': 'Classical (Selected)', 'R2': r2, 'MAE': mae, 'MSE': mse, 'RMSE': rmse}


def evaluate_pure_quantum():
    """Model 3: Pure Quantum (PCA)."""
    print("\n" + "=" * 50)
    print("MODEL 3: Pure Quantum (PCA)")
    print("=" * 50)
    
    model_path = 'models/quantum_pure_model.pth'
    if not os.path.exists(model_path):
        print(f"  Model not found at {model_path}")
        return None
    
    # Load artifacts
    pca = joblib.load('models/pca.pkl')
    preprocessor = joblib.load('models/preprocessor.pkl')
    feature_scaler = joblib.load('models/scaler_pca.pkl')
    y_scaler = joblib.load('models/scaler_y_pure.pkl')
    
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    
    # Use same subsample as training for consistent evaluation
    if len(df) > 1000:
        df = df.sample(n=1000, random_state=42)
    
    X = df.drop('Yield', axis=1)
    y = df['Yield']
    
    X_processed = preprocessor.transform(X)
    X_reduced = pca.transform(X_processed)
    X_scaled = feature_scaler.transform(X_reduced)
    
    y_array = y.values.reshape(-1, 1)
    y_scaled = y_scaler.transform(y_array)
    
    _, X_test, _, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)
    
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    
    n_qubits = 8
    n_layers = 3
    model = PureQuantumModel(n_qubits=n_qubits, n_layers=n_layers)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    
    with torch.no_grad():
        y_pred_scaled = model(X_test_t).numpy()
    
    y_pred = y_scaler.inverse_transform(y_pred_scaled)
    y_test_original = y_scaler.inverse_transform(y_test)
    
    r2 = r2_score(y_test_original, y_pred)
    mae = mean_absolute_error(y_test_original, y_pred)
    mse = mean_squared_error(y_test_original, y_pred)
    rmse = np.sqrt(mse)
    
    print(f"  R2:   {r2:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    
    return {'Model': 'Pure Quantum (PCA)', 'R2': r2, 'MAE': mae, 'MSE': mse, 'RMSE': rmse}


def evaluate_hybrid_quantum():
    """Model 4: Hybrid Quantum (Selected Features + Residual)."""
    print("\n" + "=" * 50)
    print("MODEL 4: Hybrid Quantum (Selected + Residual)")
    print("=" * 50)
    
    model_path = 'models/quantum_model_improved.pth'
    if not os.path.exists(model_path):
        print(f"  Model not found at {model_path}")
        return None
    
    # Load artifacts
    indices = joblib.load('models/feature_indices.pkl')
    feature_scaler = joblib.load('models/scaler_quantum.pkl')
    y_scaler = joblib.load('models/scaler_y.pkl')
    
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    
    if len(df) > 1000:
        df = df.sample(n=1000, random_state=42)
    
    X = df.drop('Yield', axis=1)
    y = df['Yield']
    
    preprocessor = get_preprocessor()
    X_processed = preprocessor.fit_transform(X)
    X_selected = X_processed[:, indices]
    X_scaled = feature_scaler.transform(X_selected)
    
    y_array = y.values.reshape(-1, 1)
    y_scaled = y_scaler.transform(y_array)
    
    _, X_test, _, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)
    
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    
    n_qubits = len(indices)
    n_layers = 3
    model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    
    with torch.no_grad():
        y_pred_scaled = model(X_test_t).numpy()
    
    y_pred = y_scaler.inverse_transform(y_pred_scaled)
    y_test_original = y_scaler.inverse_transform(y_test)
    
    r2 = r2_score(y_test_original, y_pred)
    mae = mean_absolute_error(y_test_original, y_pred)
    mse = mean_squared_error(y_test_original, y_pred)
    rmse = np.sqrt(mse)
    
    print(f"  R2:   {r2:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    
    return {'Model': 'Hybrid Quantum (Selected)', 'R2': r2, 'MAE': mae, 'MSE': mse, 'RMSE': rmse}


if __name__ == "__main__":
    print("=" * 60)
    print("  UNIFIED MODEL EVALUATION")
    print("=" * 60)
    
    results = []
    
    r = evaluate_classical_full()
    if r: results.append(r)
    
    r = evaluate_classical_selected()
    if r: results.append(r)
    
    r = evaluate_pure_quantum()
    if r: results.append(r)
    
    r = evaluate_hybrid_quantum()
    if r: results.append(r)
    
    # Save Results
    if results:
        os.makedirs('results', exist_ok=True)
        df_results = pd.DataFrame(results)
        df_results.to_csv('results/metrics.csv', index=False)
        
        print("\n" + "=" * 60)
        print("  SUMMARY")
        print("=" * 60)
        print(df_results.to_string(index=False))
        print(f"\nResults saved to results/metrics.csv")
