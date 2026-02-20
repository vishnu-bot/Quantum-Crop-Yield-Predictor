import torch
import pennylane as qml
import numpy as np
import os
import sys

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir) # src/
sys.path.append(src_dir)

from quantum.quantum_model import HybridQNN

def export_circuit_to_qasm():
    print("--- Exporting Quantum Circuit to IBM Composer (OpenQASM) ---")
    
    # 1. Define Model Params (Must match training)
    n_qubits = 10 
    n_layers = 4
    
    # 2. Initialize Model (Using Simulator for export)
    model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers, backend_name="lightning.qubit")
    
    # 3. Create a dummy input to trace the circuit
    # We use random data just to generate the circuit structure
    dummy_input = torch.randn(1, n_qubits) 
    
    # 4. Access the QNode
    # We need to access the underlying PennyLane QNode to export QASM
    qnode = model.q_layer.qnode
    
    # We need to run the qnode once to build it
    # We grab the weights from the initialized model
    weights = model.q_layer.weights
    
    # 5. Draw and Export
    print(f"Generating circuit for {n_qubits} qubits and {n_layers} layers...")
    
    # PennyLane 0.29+ supports distinct tape execution
    # We use qml.draw to get the text diagram first
    print("\nText Diagram:")
    print(qml.draw(qnode)(dummy_input, weights))
    
    # Export to QASM
    try:
        # Construct the tape
        with qml.tape.QuantumTape() as tape:
            # Reconstruct circuit operations manually for the tape
            qml.templates.AngleEmbedding(dummy_input[0], wires=range(n_qubits))
            qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            # Measurements are not needed for circuit visualization in Composer usually,
            # but we include them to be complete.
            [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
            
        qasm_str = tape.to_openqasm()
        
        # Save to file
        output_path = os.path.join(current_dir, "circuit.qasm")
        with open(output_path, "w") as f:
            f.write(qasm_str)
            
        print(f"\n[SUCCESS] QASM code saved to: {output_path}")
        print("INSTRUCTIONS:")
        print("1. Open this file.")
        print("2. Copy all the text.")
        print("3. Go to IBM Quantum Composer (https://quantum-computing.ibm.com/composer).")
        print("4. Paste it into the 'QASM' code editor.")
        print("5. You will see your circuit visualized immediately!")
        
    except Exception as e:
        print(f"\nError exporting to QASM: {e}")
        print("Note: Ensure you have the latest version of PennyLane installed.")

if __name__ == "__main__":
    export_circuit_to_qasm()
