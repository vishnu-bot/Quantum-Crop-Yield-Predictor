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

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data, clean_data
from src.preprocessing import get_preprocessor
from src.quantum_model import HybridQNN

def get_top_features_indices(preprocessor):
    """
    Identifies the indices of the Top 8 most important features 
    based on our previous Classical Model analysis.
    """
    # 1. Get all feature names from the preprocessor
    # Numerical
    num_features = ['Crop_Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
    
    # Categorical
    cat_transformer = preprocessor.named_transformers_['cat']
    ohe = cat_transformer.named_steps['onehot']
    cat_features = ohe.get_feature_names_out(['Crop', 'Season', 'State'])
    
    all_features = np.concatenate([num_features, cat_features])
    
    # 2. Define the Top 8 we found (Hardcoded from analysis for stability)
    # Note: Ensure these strings appear EXACTLY as they do in the OneHotEncoder output
    # 'Crop_Coconut ' might have a trailing space in the original dataset, let's be careful.
    # We will use partial matching if needed, but exact is better.
    
    target_features = [
        'Crop_Coconut', # High importance
        'Area', 
        'State_Karnataka', 
        'Annual_Rainfall', 
        'Fertilizer', 
        'Crop_Year', 
        'State_West Bengal', 
        'State_Assam'
    ]
    
    indices = []
    print("\nMapping Top Features to Indices:")
    for target in target_features:
        # Scan for match
        found = False
        for i, feature in enumerate(all_features):
             # We strip to handle potential 'Crop_Coconut ' vs 'Crop_Coconut' issues
            if target.strip() == feature.strip():
                indices.append(i)
                print(f"  [{i}] {feature}")
                found = True
                break
        if not found:
            print(f"  WARNING: Could not find feature '{target}'")
            
    return indices

def train_improved_quantum_model():
    print("--- IMPROVED QUANTUM TRAINING (Feature Selection) ---")
    
    # 1. Load Data
    df = load_data('data/crop_yield.csv')
    df = clean_data(df)
    
    X = df.drop('Yield', axis=1)
    y = df['Yield']
    
    # 2. Preprocess
    print("Preprocessing data...")
    preprocessor = get_preprocessor()
    X_processed = preprocessor.fit_transform(X)
    
    # 3. Apply Feature Selection (Instead of PCA)
    # We select only the columns corresponding to the Top 8 features
    indices = get_top_features_indices(preprocessor)
    
    if len(indices) < 8:
        print("Error: Could not find all top features. Aborting.")
        return

    print(f"Selecting {len(indices)} features: {indices}")
    X_selected = X_processed[:, indices]
    
    # Save indices for prediction later
    joblib.dump(indices, 'models/feature_indices.pkl')
    
    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    
    # 5. Convert to Tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)
    
    # 6. Initialize Model
    n_qubits = len(indices) # Should be 8
    n_layers = 4 # Increased from 2 to 4
    model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.02) # Slightly higher LR
    
    # 7. Training Loop
    epochs = 50 # Increased from 20 to 50
    batch_size = 32
    n_samples = X_train_tensor.shape[0]
    
    print(f"Starting training for {epochs} epochs...")
    start_time = time.time()
    
    model.train()
    for epoch in range(epochs):
        permutation = torch.randperm(n_samples)
        epoch_loss = 0
        
        for i in range(0, n_samples, batch_size):
            indices_batch = permutation[i:i+batch_size]
            batch_x, batch_y = X_train_tensor[indices_batch], y_train_tensor[indices_batch]
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/n_samples:.4f}")
        
    print(f"Training Time: {time.time() - start_time:.2f}s")
    
    # 8. Evaluation
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).numpy()
        
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print("\nImproved Quantum Model Performance:")
    print(f"R2 Score: {r2:.4f}")
    print(f"MSE: {mse:.4f}")
    
    torch.save(model.state_dict(), 'models/quantum_model_improved.pth')
    print("Model saved to models/quantum_model_improved.pth")

if __name__ == "__main__":
    train_improved_quantum_model()
