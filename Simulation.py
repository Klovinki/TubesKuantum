from qiskit import *
import matplotlib.pyplot as plt
from qiskit_aer import AerSimulator

circuit = QuantumCircuit(3, 3)
circuit.x(0)  # used to apply an X gate.
circuit.barrier()

circuit.h(1)
circuit.cx(1, 2)
circuit.cx(0, 1)
circuit.h(0)
circuit.barrier()

# the next step is to do the two measurements
# on q0 and q1.
circuit.measure([0, 1], [0, 1])
circuit.barrier()

circuit.cx(1, 2)
circuit.cz(0, 2)
fig_circuit = circuit.draw(output='mpl')
fig_circuit.savefig("teleportation_circuit.png", dpi=300, bbox_inches="tight")

# The first step is to call a simulator
# which we will use to perform simulations.
from qiskit.visualization import plot_histogram
simulator = AerSimulator()


# here, like before, we have given the
# classical bit 2 the value of the Quantum bit 2.
circuit.measure(2, 2)

# Now, we run the execute function,
# which takes our quantum circuit,
# the backend which we are using and
# the number of shots we want
# (shots are to increase accuracy and
# mitigate errors in Quantum Computing).
# All of this is stored in a variable called result

job = simulator.run(circuit, shots=10000)
result = job.result()
counts = result.get_counts() 

# This counts variable shows that for each possible combination,
# how many times the circuit gave a similar output
# (for example, 111 came x times, 101 came y times etc.)

# importing plot_histogram which will help us visualize the results.
fig_hist = plot_histogram(counts)
fig_hist.savefig("measurement_histogram.png", dpi=300, bbox_inches="tight")
