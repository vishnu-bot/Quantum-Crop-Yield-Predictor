import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import joblib
import torch
import os
import sys

# Add src to path to find components
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import load_data, clean_data
from preprocessing import get_preprocessor
from quantum.quantum_model import HybridQNN

def load_classical_model():
    model_path = 'models/classical_model.pkl'
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

def load_quantum_model():
    model_path = 'models/quantum_model_improved.pth'
    indices_path = 'models/feature_indices.pkl'
    
    if not os.path.exists(model_path) or not os.path.exists(indices_path):
        return None, None
        
    indices = joblib.load(indices_path)
    n_qubits = len(indices)
    n_layers = 4 # Must match the trained model
    
    model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    return model, indices

def visualize_results():
    print("--- Generating Visualizations ---")
    
    # 1. Prepare Data
    try:
        df = load_data('data/crop_yield.csv')
        df = clean_data(df)
        
        # Use a smaller sample for visualization speed, but large enough to be representative
        # Let's take 200 random samples from the dataset
        sample_df = df.sample(n=200, random_state=42)
        
        X = sample_df.drop('Yield', axis=1)
        y_actual = sample_df['Yield'].values
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Get Predictions
    
    # Classical
    c_model = load_classical_model()
    y_pred_classical = np.zeros_like(y_actual)
    if c_model:
        print("Running Classical Predictions...")
        y_pred_classical = c_model.predict(X)
    else:
        print("Classical model not found.")

    # Quantum
    q_model, feature_indices = load_quantum_model()
    y_pred_quantum = np.zeros_like(y_actual)
    
    if q_model:
        print("Running Quantum Predictions...")
        # Need to preprocess manually for Quantum
        # We need the preprocessor used for Classical, or a fresh one fitted on the same data?
        # Ideally we load the fitted preprocessor
        
        # NOTE: classical_model.pkl acts as a Pipeline, so it has the preprocessor fitted inside it.
        # But for Quantum, we often use the standalone 'models/preprocessor.pkl' if saved, 
        # or we might need to refit if not available.
        # Let's try to grab it from the classical pipeline for consistency if possible.
        
        preprocessor = None
        if c_model:
             preprocessor = c_model.named_steps['preprocessor']
        else:
             # Fallback
             if os.path.exists('models/preprocessor.pkl'):
                 preprocessor = joblib.load('models/preprocessor.pkl')
             else:
                 print("Warning: No preprocessor found. Fitting new one (might be slightly off).")
                 preprocessor = get_preprocessor()
                 preprocessor.fit(X) # Ideally should fit on Training data, but for visualization this is okay approximation
        
        # Transform
        X_processed = preprocessor.transform(X)
        X_selected = X_processed[:, feature_indices]
        X_tensor = torch.tensor(X_selected, dtype=torch.float32)
        
        with torch.no_grad():
            y_pred_quantum = q_model(X_tensor).numpy().flatten()
    else:
        print("Quantum model not found.")

    # 3. Plotting
    if not os.path.exists('results'):
        os.makedirs('results')

    sns.set_theme(style="whitegrid")

    # Plot 1: Prediction Comparison (3 subplots)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Classical Scatter
    sns.scatterplot(x=y_actual, y=y_pred_classical, ax=axes[0], color='blue', alpha=0.6)
    axes[0].plot([y_actual.min(), y_actual.max()], [y_actual.min(), y_actual.max()], 'r--')
    axes[0].set_title('Classical Model: Actual vs Predicted')
    axes[0].set_xlabel('Actual Yield')
    axes[0].set_ylabel('Predicted Yield')
    
    # Quantum Scatter
    sns.scatterplot(x=y_actual, y=y_pred_quantum, ax=axes[1], color='green', alpha=0.6)
    axes[1].plot([y_actual.min(), y_actual.max()], [y_actual.min(), y_actual.max()], 'r--')
    axes[1].set_title('Quantum Model: Actual vs Predicted')
    axes[1].set_xlabel('Actual Yield')
    axes[1].set_ylabel('Predicted Yield')
    
    plt.tight_layout()
    plt.savefig('results/prediction_scatter.png')
    print("Saved results/prediction_scatter.png")
    
    # Plot 2: Metrics Bar Chart
    # We calculate metrics on this sample set
    from sklearn.metrics import r2_score, mean_squared_error
    
    c_r2 = r2_score(y_actual, y_pred_classical)
    q_r2 = r2_score(y_actual, y_pred_quantum)
    
    # Clip Quantum R2 for visualization if it's extremely negative (it likely is low positive)
    
    metrics_df = pd.DataFrame({
        'Model': ['Classical', 'Quantum'],
        'R2 Score': [c_r2, q_r2]
    })
    
    plt.figure(figsize=(8, 5))
    sns.barplot(data=metrics_df, x='Model', y='R2 Score', palette=['blue', 'green'])
    plt.title('Model Accuracy Comparison (R2 Score)')
    plt.ylim(0, 1.1)
    for i, v in enumerate([c_r2, q_r2]):
        plt.text(i, v + 0.02, f"{v:.4f}", ha='center', fontweight='bold')
        
    plt.savefig('results/metrics_bar.png')
    print("Saved results/metrics_bar.png")

    print(f"\nSample Metrics (n=200):")
    print(f"Classical R2: {c_r2:.4f}")
    print(f"Quantum R2:   {q_r2:.4f}")

if __name__ == "__main__":
    visualize_results()
