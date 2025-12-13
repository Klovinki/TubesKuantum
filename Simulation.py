from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, state_fidelity
import numpy as np

# Create a 3-qubit quantum circuit
qc = QuantumCircuit(3)

# --- Step 1: Prepare the input state |psi> on qubit 0 ---
# |psi> = (|0> + |1>) / sqrt(2)
qc.h(0)

# --- Step 2: Create Bell pair between qubit 1 and qubit 2 ---
qc.h(1)
qc.cx(1, 2)

# Save initial statevector (before teleportation)
initial_state = Statevector.from_instruction(qc)

# --- Step 3: Alice's operations ---
qc.cx(0, 1)
qc.h(0)

# --- Step 4: Measurements (simulated via conditional gates) ---
# In statevector simulation, we emulate measurement outcomes
# by applying all possible corrections coherently

# Conditional correction operations
qc.cx(1, 2)  # X correction
qc.cz(0, 2)  # Z correction

# Final statevector after teleportation
final_state = Statevector.from_instruction(qc)

# --- Step 5: Extract reduced states for comparison ---
# Initial state of qubit 0
psi_initial = initial_state.partial_trace([1, 2])

# Final state of qubit 2
psi_final = final_state.partial_trace([0, 1])

# Compute fidelity
fidelity = state_fidelity(psi_initial, psi_final)

print("Teleportation fidelity:", fidelity)