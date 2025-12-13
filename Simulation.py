import numpy as np

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector, partial_trace, state_fidelity
from qiskit_aer import AerSimulator

from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt


# ----------------------------
# CONFIGURATION
# ----------------------------
SHOTS = 2000

# Choose the input state on q0 using U(theta, phi, lam).
# If you keep phi=lam=0, this is a real superposition with no relative phase.
theta = np.pi / 4
phi = 0
lam = 0


# ----------------------------
# PART A: STATEVECTOR + FIDELITY (Formal proof)
# Uses "coherent corrections" (controlled X/Z) to emulate feed-forward unitarily.
# ----------------------------
def build_unitary_teleportation(theta, phi, lam):
    qc = QuantumCircuit(3)

    # Prepare input state on q0
    qc.u(theta, phi, lam, 0)

    # Create Bell pair between q1-q2
    qc.h(1)
    qc.cx(1, 2)

    # Save state before teleportation (for reference)
    initial_state = Statevector.from_instruction(qc)

    # Alice operations
    qc.cx(0, 1)
    qc.h(0)

    # Coherent corrections (unitary equivalent of classical feed-forward)
    qc.cx(1, 2)  # X correction controlled by q1
    qc.cz(0, 2)  # Z correction controlled by q0

    final_state = Statevector.from_instruction(qc)

    # Reduced states: q0 initially vs q2 finally
    rho_initial_q0 = partial_trace(initial_state, [1, 2])  # keep q0
    rho_final_q2   = partial_trace(final_state, [0, 1])    # keep q2

    F = state_fidelity(rho_initial_q0, rho_final_q2)
    return qc, F


# ----------------------------
# PART B: MEASUREMENT + CLASSICAL FEED-FORWARD (Illustrative)
# Uses explicit measurements on Alice and if_test for Bob corrections.
# Then measures Bob in Z/X/Y bases to validate amplitude + phase behavior.
# ----------------------------
def build_measured_teleportation(theta, phi, lam, bob_basis="Z"):
    """
    bob_basis: "Z", "X", or "Y"
    - Z: measure directly
    - X: apply H then measure
    - Y: apply Sdg then H then measure
    """
    q = QuantumRegister(3, "q")
    c = ClassicalRegister(3, "c")  # c0 for q0 meas, c1 for q1 meas, c2 for Bob meas
    qc = QuantumCircuit(q, c)

    # Input state on q0
    qc.u(theta, phi, lam, 0)
    qc.barrier()

    # Bell pair q1-q2
    qc.h(1)
    qc.cx(1, 2)
    qc.barrier()

    # Alice ops
    qc.cx(0, 1)
    qc.h(0)
    qc.barrier()

    # Measure Alice's qubits -> classical bits
    qc.measure(0, 0)  # q0 -> c0
    qc.measure(1, 1)  # q1 -> c1
    qc.barrier()

    # Classical feed-forward: Bob's corrections based on Alice's measurement bits
    # If c1 == 1, apply X to q2
    with qc.if_test((c[1], 1)):
        qc.x(2)

    # If c0 == 1, apply Z to q2
    with qc.if_test((c[0], 1)):
        qc.z(2)

    qc.barrier()

    # Measure Bob in requested basis
    if bob_basis.upper() == "X":
        qc.h(2)
    elif bob_basis.upper() == "Y":
        qc.sdg(2)
        qc.h(2)
    # else "Z": do nothing

    qc.measure(2, 2)  # q2 -> c2

    return qc


def run_histograms(theta, phi, lam, shots=2000):
    simulator = AerSimulator()

    basis_list = ["Z", "X", "Y"]
    results = {}

    for basis in basis_list:
        qc = build_measured_teleportation(theta, phi, lam, bob_basis=basis)

        tqc = transpile(qc, simulator)
        job = simulator.run(tqc, shots=shots)
        counts = job.result().get_counts()

        # We care primarily about Bob's bit (c2). However counts includes all 3 classical bits.
        # We'll marginalize counts onto c2 by summing over c0,c1.
        bob_counts = {"0": 0, "1": 0}
        for bitstring, ct in counts.items():
            # Qiskit returns classical bits as a string; ordering is typically c2c1c0.
            # To be safe, we take the left-most bit as c2 in common Qiskit convention.
            # If your plots look swapped, see note below.
            c2 = bitstring[0]
            bob_counts[c2] += ct

        results[basis] = bob_counts

        # Save histogram figure
        fig = plot_histogram(bob_counts, title=f"Bob Measurement Basis = {basis}")
        fig.savefig(f"bob_hist_{basis}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    return results


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    # Part A: Fidelity proof
    unitary_circ, F = build_unitary_teleportation(theta, phi, lam)
    print("=== Statevector Fidelity Verification ===")
    print("Teleportation fidelity:", F)
    print()

    # Save circuit diagram (unitary version)
    try:
        fig = unitary_circ.draw("mpl")
        fig.savefig("teleportation_unitary_circuit.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Saved: teleportation_unitary_circuit.png")
    except Exception:
        print("Could not save mpl circuit diagram (matplotlib may be missing).")
        print("Text circuit:\n")
        print(unitary_circ.draw())
    print()

    # Part B: Histograms in Z/X/Y
    print("=== Measurement + Classical Feed-Forward (Histograms) ===")
    bob_results = run_histograms(theta, phi, lam, shots=SHOTS)

    for basis, bc in bob_results.items():
        total = bc["0"] + bc["1"]
        p0 = bc["0"] / total if total else 0
        p1 = bc["1"] / total if total else 0
        print(f"Basis {basis}: counts={bc}, P(0)={p0:.4f}, P(1)={p1:.4f}")

    print("\nSaved: bob_hist_Z.png, bob_hist_X.png, bob_hist_Y.png")
    print("Done.")