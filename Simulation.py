from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.primitives import StatevectorSampler
from qiskit.visualization import plot_histogram, plot_bloch_multivector
import numpy as np
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
# Define the state you want to teleport
# Here we create a random state or a specific one. 
# Let's use a specific rotation to make it easy to verify visually.
# Rotate X by 45 degrees (pi/4)
theta = np.pi / 4  
phi = 0
lam = 0

def create_circuit():
    # 1. Initialize Registers
    # q0: The source qubit (Alice's message)
    # q1: Alice's half of the entangled pair
    # q2: Bob's half of the entangled pair
    q = QuantumRegister(3, name="q")
    
    # c0, c1: Classical bits to store Alice's measurements
    # c2: Classical bit to store Bob's final result (for verification)
    c = ClassicalRegister(3, name="c")
    
    qc = QuantumCircuit(q, c)

    # 2. Prepare the Initial State (The Message) on q0
    # We apply a U gate to create the specific state |psi> we want to send
    qc.u(theta, phi, lam, 0)
    qc.barrier() # Visual separator

    # 3. Create Bell State (Entanglement) between q1 and q2
    qc.h(1)      # Hadamard on q1
    qc.cx(1, 2)  # CNOT q1 -> q2
    qc.barrier()

    # 4. Alice's Operations (Teleportation Protocol)
    qc.cx(0, 1)  # CNOT q0 -> q1
    qc.h(0)      # Hadamard on q0
    qc.barrier()

    # 5. Alice Measures her qubits
    qc.measure(0, 0) # Measure q0 into c0
    qc.measure(1, 1) # Measure q1 into c1
    qc.barrier()

    # 6. Conditional Corrections on Bob's Qubit (q2)
    # If Alice measured 1 on q1 (c1==1), apply X (bit flip)
    with qc.if_test((c[1], 1)):
        qc.x(2)
        
    # If Alice measured 1 on q0 (c0==1), apply Z (phase flip)
    with qc.if_test((c[0], 1)):
        qc.z(2)
        
    return qc

# --- EXECUTION ---
print("Building Quantum Circuit...")
qc = create_circuit()

# Draw the circuit
print("Generating Circuit Diagram...")
qc.draw(output='mpl', filename='circuit_diagram.png')
print("Saved: circuit_diagram.png")

# To verify, we will measure Bob's qubit (q2) at the end
# q2 should now behave exactly like the initial q0
qc.measure(2, 2)

# Simulate
print("Running Simulation on Aer...")
from qiskit_aer import AerSimulator
simulator = AerSimulator()
job = simulator.run(qc, shots=1000)
result = job.result()
counts = result.get_counts()

# Plot results
print("Generating Histogram...")
plot_histogram(counts, filename='teleportation_results.png')
print("Saved: teleportation_results.png")

print("\nSimulation Complete.")
print("Check the generated .png files to include in your paper.")