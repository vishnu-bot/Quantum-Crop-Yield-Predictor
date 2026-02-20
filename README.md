# Quantum vs Classical Crop Yield Prediction

A comparative study of Classical Machine Learning and Quantum Machine Learning for crop yield prediction, built as a final year research project.

## Research Objective

Investigate whether Quantum Machine Learning (QML) techniques can match or outperform classical ML models for agricultural yield prediction — and understand the current limitations of quantum approaches.

## The 4 Models

| # | Model | Approach | Features | R² Score |
|---|-------|----------|----------|----------|
| 1 | **Classical (Full)** | Gradient Boosting | All features (~100 after OHE) | **0.9733** |
| 2 | **Classical (Selected)** | Gradient Boosting | Top 8 features | **0.9746** |
| 3 | **Pure Quantum** | Quantum Circuit + Linear | 8 PCA components | 0.0449 |
| 4 | **Hybrid Quantum** | Quantum + Residual Skip | Top 8 selected features | **0.6467** |

## Key Findings

- **Classical ML** achieves excellent accuracy (~97%) with Gradient Boosting on this dataset.
- **Pure Quantum** struggles significantly (R²=0.04) due to the limited expressibility of a shallow quantum circuit with only a simple linear output.
- **Hybrid Quantum** with a residual connection achieves R²=0.65, demonstrating that combining quantum and classical techniques can extract meaningful patterns.
- The **residual connection** was the key architectural innovation that boosted quantum model performance from ~0.04 to ~0.65.

## Tech Stack

- **Quantum ML**: [PennyLane](https://pennylane.ai/) (quantum circuits), PennyLane-Lightning (high-performance simulator)
- **Classical ML**: scikit-learn (Gradient Boosting Regressor)
- **Deep Learning**: PyTorch (hybrid neural network training)
- **Data**: pandas, numpy, scikit-learn (preprocessing, PCA)
- **Visualization**: matplotlib, seaborn

## Project Structure

```
├── data/
│   └── crop_yield.csv                  # Dataset (19,689 records)
├── models/                             # Saved model weights & preprocessors
├── results/                            # Evaluation metrics & plots
│   ├── metrics.csv                     # All model metrics
│   ├── r2_comparison.png               # R² bar chart
│   ├── metrics_comparison.png          # R², MAE, RMSE comparison
│   ├── prediction_scatter.png          # Actual vs Predicted (2×2 grid)
│   ├── feature_importance.png          # Top 10 features
│   └── data_distribution.png           # Yield distribution
├── src/
│   ├── data_loader.py                  # Data loading & cleaning
│   ├── preprocessing.py                # Feature preprocessing pipeline
│   ├── evaluate_all.py                 # Unified 4-model evaluation
│   ├── visualize_results.py            # Research-quality visualizations
│   ├── classical/
│   │   ├── classical_model.py          # GBR model builder
│   │   ├── train_classical.py          # Model 1: Classical (Full)
│   │   ├── train_classical_selected.py # Model 2: Classical (Selected)
│   │   ├── analyze_features.py         # Feature importance analysis
│   │   └── predict_classical.py        # Classical prediction
│   └── quantum/
│       ├── quantum_model.py            # PureQuantumModel + HybridQNN
│       ├── train_quantum.py            # Model 3: Pure Quantum (PCA)
│       ├── train_quantum_improved.py   # Model 4: Hybrid Quantum
│       └── predict_quantum.py          # Quantum prediction
└── README.md
```

## Quick Start

### Setup
```bash
python -m venv venv
source venv/bin/activate
pip install torch pennylane pennylane-lightning pandas numpy scikit-learn joblib matplotlib seaborn
```

### Train All Models
```bash
# Classical models (fast, ~10 seconds each)
python src/classical/train_classical.py
python src/classical/train_classical_selected.py

# Quantum models (slower, ~2 minutes each on simulator)
python src/quantum/train_quantum.py
python src/quantum/train_quantum_improved.py
```

### Evaluate & Visualize
```bash
python src/evaluate_all.py          # Prints metrics + saves CSV
python src/visualize_results.py     # Generates 5 research plots
```

## Dataset

The dataset contains **19,689 records** of Indian crop yield data with features:
- **Categorical**: Crop (124 types), Season (6), State (33)
- **Numerical**: Area, Annual Rainfall, Fertilizer, Pesticide, Crop Year
- **Target**: Yield (kg/hectare)

## Acknowledgments

- [PennyLane](https://pennylane.ai/) — Quantum machine learning framework
- [PyTorch](https://pytorch.org/) — Deep learning backend
- [scikit-learn](https://scikit-learn.org/) — Classical ML and preprocessing
