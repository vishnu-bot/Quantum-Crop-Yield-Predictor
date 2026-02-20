import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib
import os
import sys
import argparse

# Add parent directory to path to import from src
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir) # src/
sys.path.append(src_dir)

from quantum.quantum_model import HybridQNN
from data_loader import load_data, clean_data
from preprocessing import get_preprocessor

def run_on_real_quantum(ibm_token, n_samples=10):
    print(f"--- Running on REAL IBM Quantum Hardware (Samples: {n_samples}) ---")
    
    # 1. Load Resources
    print("Loading resources...")
    try:
        scaler = joblib.load('models/scaler_quantum.pkl')
        indices = joblib.load('models/feature_indices.pkl')
        # We need the state dict
        if not os.path.exists('models/quantum_model_improved.pth'):
             print("Error: Trained model 'models/quantum_model_improved.pth' not found. Train first!")
             return
    except FileNotFoundError as e:
        print(f"Error loading models: {e}")
        print("Please run 'src/quantum/train_quantum_improved.py' first.")
        return

    # 2. Load and Prepare ONE Batch of Data
    # Real quantum computers are slow, so we only test a few samples
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    
    X = df.drop('Yield', axis=1)
    y = df['Yield']
    
    # Preprocess
    preprocessor = get_preprocessor()
    # We need to fit the preprocessor same as training... 
    # Ideally we should have saved the preprocessor too, but for now we refit (assuming deterministic)
    # Better practice: Load the preprocessor from training if saved, or fit on full data
    X_processed = preprocessor.fit_transform(X)
    
    # Select Features
    X_selected = X_processed[:, indices]
    
    # Scale (Critical!)
    X_scaled = scaler.transform(X_selected)
    
    # Take random samples
    # We grab indices from the end (test set likely) or random
    idx = np.random.choice(len(X_scaled), n_samples, replace=False)
    X_sample = X_scaled[idx]
    y_sample = y.values[idx]
    
    X_tensor = torch.tensor(X_sample, dtype=torch.float32)
    
    # 3. Initialize Model with IBM Backend
    n_qubits = len(indices)
    n_layers = 4
    
    print(f"Connecting to IBM Quantum... (This may take a moment)")
    # Initialize model with Real Hardware Backend
    model = HybridQNN(
        n_qubits=n_qubits, 
        n_layers=n_layers, 
        backend_name="qiskit.ibmq", 
        ibm_token=ibm_token
    )
    
    # Load Weights
    # Note: We load weights trained on the simulator
    model.load_state_dict(torch.load('models/quantum_model_improved.pth'))
    model.eval()
    
    # 4. Run Inference
    print(f"Sending {n_samples} circuits to IBM Quantum queue...")
    print("WARNING: This can take minutes to hours depending on the queue position.")
    
    start_time = None
    import time
    start_time = time.time()
    
    with torch.no_grad():
        # Running one by one to monitor progress or as a batch?
        # Batch is better for queue, but Qiskit plugin handles it.
        y_pred = model(X_tensor).numpy()
        
    duration = time.time() - start_time
    print(f"Finished in {duration:.2f} seconds.")
    
    # 5. Results
    print("\nResults (Real Quantum Hardware):")
    print(f"{'Actual':<10} | {'Predicted':<10} | {'Diff':<10}")
    print("-" * 35)
    for i in range(n_samples):
        act = y_sample[i]
        pred = y_pred[i][0]
        diff = abs(act - pred)
        print(f"{act:<10.2f} | {pred:<10.2f} | {diff:<10.2f}")
        
    from sklearn.metrics import r2_score, mean_squared_error
    # Only calculate if n_samples > 1
    if n_samples > 1:
        mse = mean_squared_error(y_sample, y_pred)
        print(f"\nMini-Batch MSE: {mse:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on real IBM Quantum hardware")
    parser.add_argument("--token", type=str, required=True, help="Your IBM Quantum API Token")
    parser.add_argument("--samples", type=int, default=5, help="Number of samples to test (keep low for speed)")
    
    args = parser.parse_args()
    
    run_on_real_quantum(args.token, args.samples)
