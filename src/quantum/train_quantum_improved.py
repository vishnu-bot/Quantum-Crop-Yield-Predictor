"""
Model 4: Hybrid Quantum-Classical Neural Network.

Uses Top 8 selected features with a residual/skip connection that 
concatenates quantum circuit output with original classical features.
This allows the model to leverage both quantum patterns and 
classical correlations for better accuracy.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import os
import time
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from data_loader import load_data, clean_data
from preprocessing import get_preprocessor
from quantum_model import HybridQNN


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


def train_hybrid_quantum():
    print("=" * 60)
    print("MODEL 4: Hybrid Quantum-Classical (Selected Features)")
    print("=" * 60)
    
    # 1. Load Data
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    
    # Subsample for simulator speed
    if len(df) > 1000:
        print(f"Subsampling from {len(df)} to 1000 rows...")
        df = df.sample(n=1000, random_state=42)
    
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
    
    # 4. Scale features to [-pi, pi] for Angle Embedding
    feature_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_scaled = feature_scaler.fit_transform(X_selected)
    
    # 5. Scale Target
    y_array = y.values.reshape(-1, 1)
    y_scaler = StandardScaler()
    y_scaled = y_scaler.fit_transform(y_array)
    
    # 6. Save artifacts
    os.makedirs('models', exist_ok=True)
    joblib.dump(indices, 'models/feature_indices.pkl')
    joblib.dump(feature_scaler, 'models/scaler_quantum.pkl')
    joblib.dump(y_scaler, 'models/scaler_y.pkl')
    
    # 7. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.2, random_state=42
    )
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)
    
    # 8. Initialize Model
    n_qubits = len(indices)
    n_layers = 3
    model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    # 9. Training Loop
    epochs = 100
    batch_size = 32
    n_samples = X_train_t.shape[0]
    
    print(f"Training for {epochs} epochs...")
    start_time = time.time()
    
    model.train()
    for epoch in range(epochs):
        permutation = torch.randperm(n_samples)
        epoch_loss = 0
        
        for i in range(0, n_samples, batch_size):
            idx = permutation[i:i+batch_size]
            batch_x, batch_y = X_train_t[idx], y_train_t[idx]
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / (n_samples / batch_size)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
        scheduler.step(epoch_loss)
    
    training_time = time.time() - start_time
    print(f"Training Time: {training_time:.2f}s")
    
    # 10. Evaluation
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test_t).numpy()
    
    y_pred = y_scaler.inverse_transform(y_pred_scaled)
    y_test_original = y_scaler.inverse_transform(y_test_t.numpy())
    
    r2 = r2_score(y_test_original, y_pred)
    mae = mean_absolute_error(y_test_original, y_pred)
    mse = mean_squared_error(y_test_original, y_pred)
    
    print(f"\nHybrid Quantum Model Performance:")
    print(f"  R2 Score: {r2:.4f}")
    print(f"  MAE:      {mae:.4f}")
    print(f"  MSE:      {mse:.4f}")
    
    # 11. Save Model
    torch.save(model.state_dict(), 'models/quantum_model_improved.pth')
    print("Model saved to models/quantum_model_improved.pth")
    
    return r2, mae, mse


if __name__ == "__main__":
    train_hybrid_quantum()
