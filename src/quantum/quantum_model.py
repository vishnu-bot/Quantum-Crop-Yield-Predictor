"""
Quantum Model Definitions for Crop Yield Prediction.

Contains two architectures:
1. PureQuantumModel - Quantum circuit with a single linear output (no classical skip).
2. HybridQNN - Quantum circuit + residual connection to a deeper classical NN.
"""
import pennylane as qml
import torch
import torch.nn as nn


class PureQuantumModel(nn.Module):
    """
    Pure Quantum Neural Network.
    
    Architecture: AngleEmbedding → StronglyEntanglingLayers → PauliZ Measurements → Linear(1)
    
    This model has NO classical skip connection. The prediction comes entirely
    from the quantum circuit's learned parameters, followed by a single linear layer.
    Used with PCA-reduced features.
    """
    def __init__(self, n_qubits, n_layers):
        super(PureQuantumModel, self).__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Quantum Device (Simulator)
        self.dev = qml.device("lightning.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface='torch')
        def circuit(inputs, weights):
            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # Simple linear output — no deep classical network
        self.output_layer = nn.Linear(n_qubits, 1)

    def forward(self, x):
        x = self.q_layer(x)
        x = self.output_layer(x)
        return x


class HybridQNN(nn.Module):
    """
    Hybrid Quantum-Classical Neural Network with Residual Connection.
    
    Architecture: 
        Input → [Quantum Circuit] → Q_Output
        [Q_Output ⊕ Input] → Linear(32) → ReLU → Dropout → Linear(16) → ReLU → Linear(1)
    
    The residual/skip connection concatenates the original classical features 
    with the quantum circuit output, allowing the model to leverage both 
    quantum-learned patterns and classical feature correlations.
    Used with selected features (Top 8).
    """
    def __init__(self, n_qubits, n_layers, backend_name="lightning.qubit"):
        super(HybridQNN, self).__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Quantum Device (Simulator)
        self.dev = qml.device("lightning.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface='torch')
        def circuit(inputs, weights):
            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # Classical post-processing with Residual Connection
        # Input = quantum output (n_qubits) + original features (n_qubits) = 2 * n_qubits
        self.post_processing = nn.Sequential(
            nn.Linear(2 * n_qubits, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        # Quantum part
        x_q = self.q_layer(x)
        
        # Residual: concatenate quantum output with original input
        x_combined = torch.cat((x_q, x), dim=1)
        
        # Classical post-processing
        out = self.post_processing(x_combined)
        return out
