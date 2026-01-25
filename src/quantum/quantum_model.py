import pennylane as qml
import torch
import torch.nn as nn

class HybridQNN(nn.Module):
    def __init__(self, n_qubits, n_layers):
        """
        Hybrid Quantum-Classical Neural Network.
        
        Args:
            n_qubits (int): Number of qubits (must match input feature dimension).
            n_layers (int): Number of layers in the variational quantum circuit.
        """
        super(HybridQNN, self).__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # Define the Quantum Device
        # 'lightning.qubit' is a fast C++ backend simulator
        self.dev = qml.device("lightning.qubit", wires=n_qubits)
        
        # Define the Quantum Node (Circuit)
        @qml.qnode(self.dev, interface='torch')
        def circuit(inputs, weights):
            # 1. Embedding: Encode classical data into quantum state
            # AngleEmbedding rotates qubits based on input feature values
            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            
            # 2. Variational Layers: Entangle qubits and rotate them with trainable weights
            qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            
            # 3. Measurement: Expectation value of PauliZ on each qubit
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        
        # Initialize quantum weights
        # StronglyEntanglingLayers requires weights of shape (n_layers, n_qubits, 3)
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(circuit, weight_shapes)
        
        # Classical Post-processing
        # Map qubit outputs (range -1 to 1) to typical Yield values
        self.final_layer = nn.Linear(n_qubits, 1)

    def forward(self, x):
        # 1. Pass through Quantum Layer
        x = self.q_layer(x)
        
        # 2. Pass through Classical post-processing to get Yield prediction
        x = self.final_layer(x)
        return x
