from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace, state_fidelity

qc = QuantumCircuit(3)

# Input state |+> on q0
qc.h(0)

# Bell pair on q1-q2
qc.h(1)
qc.cx(1, 2)

initial_state = Statevector.from_instruction(qc)

# Alice ops
qc.cx(0, 1)
qc.h(0)

# Coherent corrections (unitary feed-forward)
qc.cx(1, 2)   # X correction controlled by q1
qc.cz(0, 2)   # Z correction controlled by q0

final_state = Statevector.from_instruction(qc)

# --- Correct partial trace usage ---
rho_initial_q0 = partial_trace(initial_state, [1, 2])  # keep q0
rho_final_q2   = partial_trace(final_state, [0, 1])    # keep q2

fidelity = state_fidelity(rho_initial_q0, rho_final_q2)
print("Teleportation fidelity:", fidelity)
