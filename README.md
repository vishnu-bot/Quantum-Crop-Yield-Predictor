# Crop Yield Prediction using Hybrid Quantum-Classical Neural Networks

This project implements a Hybrid Quantum-Classical Neural Network (HQNN) to predict crop yields. It demonstrates the integration of Quantum Machine Learning (QML) techniques with classical deep learning frameworks to solve regression problems in agriculture.

## Overview

The goal is to predict crop yield based on various environmental and agricultural factors such as:
- **Crop Type**
- **Season**
- **State**
- **Area**
- **Annual Rainfall**
- **Fertilizer Usage**
- **Pesticide Usage**

The project explores whether quantum circuits can capture complex patterns in the data more effectively or efficiently than purely classical models. It uses **PennyLane** for quantum circuit simulation and **PyTorch** for the neural network architecture.

## Features

- **Data Loading & Cleaning**: Robust handling of agricultural datasets, including missing value imputation and outlier removal.
- **Preprocessing**: 
  - One-Hot Encoding for categorical variables (Crop, Season, State).
  - Standard Scaling for numerical features.
  - **PCA (Principal Component Analysis)**: Reducing high-dimensional feature space to match the limited number of qubits in the quantum circuit.
- **Hybrid Quantum Model**:
  - **Quantum Layer**: Variational Quantum Circuit (VQC) using `AngleEmbedding` and `StronglyEntanglingLayers`.
  - **Classical Layer**: PyTorch linear layers for final prediction.
- **Training**: Custom training loop with Mean Squared Error (MSE) loss and Adam optimizer.

## Dependencies

The project requires the following Python libraries:

- `python >= 3.8`
- `torch`
- `pennylane`
- `pandas`
- `numpy`
- `scikit-learn`
- `joblib`

## Installation

1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd <repository_name>
   ```

2. (Optional) Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install torch pennylane pandas numpy scikit-learn joblib
   ```

## Usage

### 1. Train the Quantum Model

To train the hybrid quantum-classical model:

```bash
python src/train_quantum.py
```

This script will:
- Load the dataset from `data/crop_yield.csv`.
- Preprocess the data and apply PCA.
- Train the `HybridQNN` model.
- Save the trained model to `models/quantum_model.pth`.
- Save the preprocessor and PCA objects for inference.

### 2. Classical Baseline (Optional)

If you want to compare with a classical baseline (assuming `train_classical.py` exists):

```bash
python src/train_classical.py
```

## Project Structure

```
.
├── data/
│   └── crop_yield.csv      # Dataset file
├── models/                 # Saved models and preprocessors
├── src/
│   ├── classical/          # Classical ML scripts
│   │   ├── train_classical.py
│   │   ├── predict_classical.py
│   │   └── ...
│   ├── quantum/            # Quantum ML scripts
│   │   ├── train_quantum.py
│   │   ├── train_quantum_improved.py
│   │   └── ...
│   ├── data_loader.py      # Shared data loading
│   └── preprocessing.py    # Shared preprocessing
├── README.md               # Project documentation
└── .gitignore
```

## Acknowledgments

- **PennyLane**: For the excellent quantum machine learning library.
- **PyTorch**: For the deep learning backend.
