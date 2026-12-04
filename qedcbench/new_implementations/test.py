import sys
import matplotlib.pyplot as plt
import os
import copy
import numpy as np

# 1. Add qedclib/qiskit directory to Python path so 'import execute' works
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../qedclib/qiskit')))

# 2. Add qedcbench directory so your local benchmark modules (like deutsch_jozsa) still work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))



from deutsch_jozsa import dj_benchmark
from bernstein_vazirani import bv_benchmark
from hidden_shift import hs_benchmark
from quantum_fourier_transform import qft_benchmark
from grovers import grovers_benchmark
from phase_estimation import pe_benchmark
from hhl import hhl_benchmark
from amplitude_estimation import ae_benchmark
from monte_carlo import mc_benchmark
from hamiltonian_simulation import hamiltonian_simulation_benchmark
from vqe import vqe_benchmark
from shors import shors_benchmark

from qedclib import metrics
from qedclib.qiskit import execute as ex


app_args = dict(
    min_qubits = 2,
    max_qubits = 8,
    skip_qubits = 1,
    max_circuits = 3,
    num_shots = 100,
) 

# IonQ  ========================================================================================

backend_id = "ionq_simulator"
provider_name = "IonQProvider"
provider_module_name = "qiskit_ionq"

# ex.set_execution_target(backend_id=backend_id, provider_name=provider_name, provider_module_name=provider_module_name)  # Note: this does not work because ionq backend do not suppor the load_account() method. You need to create the provider object and pass it to the set_execution_target() function instead.

# from qiskit_ionq import IonQProvider
# Create and authenticate the provider
# ionq_provider = IonQProvider()

# Retrieve the backend
# ionq_backend = ionq_provider.get_backend("ionq_simulator")

# Pass the backend object to your function
# ex.set_execution_target(
#     backend_id="ionq_simulator",
#     provider_backend=ionq_backend
# )


# Quantinuum  ===================================================================================  Note: This still presents dependency issues and cannot be run yet

# exec_args = dict(
#     backend_id="H1-2E",
#     provider_module_name="qiskit_quantinuum",
#     provider_name="Quantinuum"
# )

# ex.set_execution_target(
#     backend_id="H1-2E",
#     provider_module_name="qiskit_quantinuum",
#     provider_name="Quantinuum",
# )

# bv_benchmark.run(**app_args, **exec_args, draw_circuits=False, plot_results=False)


# IQM  =========================================================================================
from iqm.qiskit_iqm import IQMFakeAdonis

iqm_backend = IQMFakeAdonis()

# Configure your QED-C framework
ex.set_execution_target(
    backend_id='facade_adonis',
    provider_backend=iqm_backend
)