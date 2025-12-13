import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector, partial_trace, state_fidelity
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram


# ----------------------------
# CONFIGURATION
# ----------------------------
SHOTS = 2000

# Input state on q0 using U(theta, phi, lam)
theta = np.pi / 4
phi = 0
lam = 0


# ----------------------------
# PART A: STATEVECTOR + FIDELITY (Formal verification)
# Coherent/unitary teleportation (emulates classical feed-forward unitarily)
# ----------------------------
def build_unitary_teleportation(theta, phi, lam):
    qc = QuantumCircuit(3)

    # Prepare input state on q0
    qc.u(theta, phi, lam, 0)

    # Create Bell pair between q1-q2
    qc.h(1)
    qc.cx(1, 2)

    # Reference state before teleportation
    initial_state = Statevector.from_instruction(qc)

    # Alice operations
    qc.cx(0, 1)
    qc.h(0)

    # Coherent corrections (unitary equivalent of classical feed-forward)
    qc.cx(1, 2)  # X correction controlled by q1
    qc.cz(0, 2)  # Z correction controlled by q0

    # Final state after teleportation
    final_state = Statevector.from_instruction(qc)

    # Reduced states for comparison: q0 initially vs q2 finally
    rho_initial_q0 = partial_trace(initial_state, [1, 2])  # keep q0
    rho_final_q2   = partial_trace(final_state, [0, 1])    # keep q2

    F = state_fidelity(rho_initial_q0, rho_final_q2)
    return qc, F


# ----------------------------
# PART B: MEASUREMENT + CLASSICAL FEED-FORWARD (Illustrative)
# Produces the "IF X / IF Z" circuit figure and Bob histograms in Z/X/Y
# ----------------------------
def build_measured_teleportation(theta, phi, lam, bob_basis="Z", measure_bob=True):
    """
    bob_basis: "Z", "X", "Y" (basis to measure Bob's qubit)
    measure_bob: if False, does not measure Bob (useful for clean circuit figure)
    """
    q = QuantumRegister(3, "q")
    c = ClassicalRegister(3, "c")  # c0=q0 meas, c1=q1 meas, c2=Bob meas
    qc = QuantumCircuit(q, c)

    # 1) Prepare input state on q0
    qc.u(theta, phi, lam, 0)
    qc.barrier()

    # 2) Create Bell pair q1-q2
    qc.h(1)
    qc.cx(1, 2)
    qc.barrier()

    # 3) Alice operations
    qc.cx(0, 1)
    qc.h(0)
    qc.barrier()

    # 4) Measure Alice's qubits -> classical bits
    qc.measure(0, 0)  # q0 -> c0
    qc.measure(1, 1)  # q1 -> c1
    qc.barrier()

    # 5) Classical feed-forward corrections on Bob (q2)
    with qc.if_test((c[1], 1)):
        qc.x(2)

    with qc.if_test((c[0], 1)):
        qc.z(2)

    qc.barrier()

    # 6) Optionally measure Bob in chosen basis
    if measure_bob:
        b = bob_basis.upper()
        if b == "X":
            qc.h(2)
        elif b == "Y":
            qc.sdg(2)
            qc.h(2)
        # else "Z": measure directly

        qc.measure(2, 2)  # q2 -> c2

    return qc


def marginalize_to_bob(counts, bob_bit_index_from_right=2):
    """
    counts keys are bitstrings for classical register 'c'.
    Often Qiskit orders them as c2c1c0 (left-to-right), but this can vary.

    This function extracts Bob's bit c2 robustly by indexing from the right:
    - c0 is rightmost -> index 0 from right
    - c1 -> index 1 from right
    - c2 -> index 2 from right  (default)
    """
    bob_counts = {"0": 0, "1": 0}
    for bitstring, ct in counts.items():
        # Remove spaces (some versions include them)
        s = bitstring.replace(" ", "")
        c2 = s[-(bob_bit_index_from_right + 1)]
        bob_counts[c2] += ct
    return bob_counts


def run_bob_histograms(theta, phi, lam, shots=2000):
    simulator = AerSimulator()

    results = {}
    for basis in ["Z", "X", "Y"]:
        qc = build_measured_teleportation(theta, phi, lam, bob_basis=basis, measure_bob=True)

        tqc = transpile(qc, simulator)
        job = simulator.run(tqc, shots=shots)
        counts = job.result().get_counts()

        # Marginalize to Bob's classical bit c2
        bob_counts = marginalize_to_bob(counts, bob_bit_index_from_right=2)
        results[basis] = bob_counts

        # Save histogram
        fig = plot_histogram(bob_counts, title=f"Bob Measurement Basis = {basis}")
        fig.savefig(f"bob_hist_{basis}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    return results


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    # 1) Formal proof: statevector fidelity
    unitary_circ, F = build_unitary_teleportation(theta, phi, lam)
    print("=== Statevector Fidelity Verification ===")
    print("Teleportation fidelity:", F)
    print()

    # 2) Circuit figure like your screenshot: measured + IF blocks (no Bob measurement for cleaner look)
    qc_if = build_measured_teleportation(theta, phi, lam, measure_bob=False)

    try:
        fig = qc_if.draw(output="mpl", fold=-1)  # fold=-1 prevents line wrapping
        fig.savefig("teleportation_if_circuit.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Saved: teleportation_if_circuit.png")
    except Exception as e:
        print("Could not save mpl circuit diagram. Showing text circuit instead.")
        print("Reason:", e)
        print(qc_if.draw())
    print()

    # 3) Histograms in Z/X/Y bases
    print("=== Measurement + Classical Feed-Forward (Histograms) ===")
    bob_results = run_bob_histograms(theta, phi, lam, shots=SHOTS)

    for basis, bc in bob_results.items():
        total = bc["0"] + bc["1"]
        p0 = bc["0"] / total if total else 0
        p1 = bc["1"] / total if total else 0
        print(f"Basis {basis}: counts={bc}, P(0)={p0:.4f}, P(1)={p1:.4f}")

    print("\nSaved: bob_hist_Z.png, bob_hist_X.png, bob_hist_Y.png")
    print("Done.")