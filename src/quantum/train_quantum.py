import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import os
import time
import sys

# Add parent directory (src) to system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import load_data, clean_data
from preprocessing import get_preprocessor
from quantum_model import HybridQNN

def train_quantum_model():
    print("Initializing Quantum Training...")
    
    # 1. Load and Clean Data
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    
    X = df.drop('Yield', axis=1)
    y = df['Yield']
    
    # 2. Preprocess Data
    # Quantum circuits handle standard scaled data (approx -pi to pi range) better
    # We use the same preprocessor structure but need to run it explicitly
    print("Preprocessing data...")
    preprocessor = get_preprocessor()
    
    # Split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Fit and Transform Features
    X_train_processed = preprocessor.fit_transform(X_train_raw)
    X_test_processed = preprocessor.transform(X_test_raw)
    
    # PCA reduction (Optional but Recommended for Quantum)
    # Quantum circuits simulate slowly with many qubits. 
    # The OneHotEncoded data might have ~35+ features (States + Seasons + Crops).
    # A 35-qubit simulation is VERY slow on classical hardware.
    # We will use PCA to reduce to a manageable number of qubits (e.g., 8 or 10)
    from sklearn.decomposition import PCA
    n_qubits = 8 # Fit on a standard laptop simulator reasonable fast
    pca = PCA(n_components=n_qubits)
    
    print(f"Reducing dimensions to {n_qubits} for Quantum Circuit speed...")
    X_train_reduced = pca.fit_transform(X_train_processed)
    X_test_reduced = pca.transform(X_test_processed)
    
    # Save PCA and Preprocessor for inference later
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    joblib.dump(pca, 'models/pca.pkl')
    
    # 3. Convert to PyTorch Tensors
    X_train_tensor = torch.tensor(X_train_reduced, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    
    X_test_tensor = torch.tensor(X_test_reduced, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)
    
    # 4. Initialize Model
    # Improving Model: Increasing layers allows the circuit to learn more complex patterns
    n_layers = 3 
    model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    # 5. Training Loop
    # Improving Model: More epochs to allow convergence
    epochs = 30 
    batch_size = 32
    n_samples = X_train_tensor.shape[0]
    
    print(f"Starting training for {epochs} epochs...")
    start_time = time.time()
    
    model.train()
    for epoch in range(epochs):
        permutation = torch.randperm(n_samples)
        epoch_loss = 0
        
        for i in range(0, n_samples, batch_size):
            indices = permutation[i:i+batch_size]
            batch_x, batch_y = X_train_tensor[indices], y_train_tensor[indices]
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/n_samples:.4f}")
        
    print(f"Training Time: {time.time() - start_time:.2f}s")
    
    # 6. Evaluation
    model.eval()
    with torch.no_grad():
        y_pred_tensor = model(X_test_tensor)
        y_pred = y_pred_tensor.numpy()
        
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print("\nQuantum Model Performance:")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    
    # Save Model State
    torch.save(model.state_dict(), 'models/quantum_model.pth')
    print("Quantum model saved to models/quantum_model.pth")

if __name__ == "__main__":
    train_quantum_model()
