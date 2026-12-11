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

from qedclib.store_plot import get_plt_objects


def flatten_axes(axes_input):
    """Safely flattens any single Axis, list, tuple, or NumPy array of axes into a standard list."""
    if isinstance(axes_input, np.ndarray):
        return list(axes_input.flat)
    elif isinstance(axes_input, (list, tuple)):
        return list(axes_input)
    else:
        return [axes_input]


# TODO: This function is still only working for the bar charts and not fo the volumetric plots
def combine_optimization_plots(fig_axes_list, optimization_levels, benchmark_name, backend_id):
    """
    Takes a list of (fig, axes) tuples, extracts their bar patches and lines,
    and arranges them side-by-side into a single multi-panel subplot grid.
    """
    num_opts = len(fig_axes_list)
    if num_opts == 0:
        return None, None

    # Determine the number of rows (metrics) from the first captured figure
    _, first_axes = fig_axes_list[0]
    flat_first_axes = flatten_axes(first_axes)
    num_rows = len(flat_first_axes)

    # Create a new combined figure grid (Rows = Metrics, Columns = Optimization Levels)
    fig_combined, axs_combined = plt.subplots(
        nrows=num_rows, 
        ncols=num_opts, 
        figsize=(4 * num_opts, 2.5 * num_rows), 
        squeeze=False, 
        sharex='col'
    )

    for col_idx, (opt_lvl, (orig_fig, orig_axes)) in enumerate(zip(optimization_levels, fig_axes_list)):
        flat_orig_axes = flatten_axes(orig_axes)

        for row_idx, orig_ax in enumerate(flat_orig_axes):
            if row_idx >= num_rows:
                break
                
            target_ax = axs_combined[row_idx, col_idx]

            # 1. Set column headers on the top row
            if row_idx == 0:
                target_ax.set_title(f"Opt Level {opt_lvl}", fontsize=11, fontweight="bold")

            # 2. Copy Y-axis label on the first column
            if col_idx == 0:
                ylabel = orig_ax.get_ylabel()
                if ylabel:
                    target_ax.set_ylabel(ylabel, fontsize=9)

            # 3. Copy axis limits and grid settings
            target_ax.set_ylim(orig_ax.get_ylim())
            target_ax.set_xlim(orig_ax.get_xlim())
            target_ax.grid(True, axis='y', linestyle='--', alpha=0.6)

            # 4. Extract bar rectangles from original subplot and redraw them
            for patch in orig_ax.patches:
                if isinstance(patch, plt.Rectangle):
                    x = patch.get_x()
                    y = patch.get_y()
                    width = patch.get_width()
                    height = patch.get_height()
                    color = patch.get_facecolor()
                    alpha = patch.get_alpha()
                    
                    if width > 0 and height > 0:
                        target_ax.bar(x, height, width=width, bottom=y, color=color, alpha=alpha, zorder=3)

            # 5. Extract lines/error bars from original subplot and redraw them
            for line in orig_ax.get_lines():
                xdata = line.get_xdata()
                ydata = line.get_ydata()
                if len(xdata) > 0 and len(ydata) > 0:
                    target_ax.plot(
                        xdata, ydata, 
                        color=line.get_color(), 
                        marker=line.get_marker(), 
                        linestyle=line.get_linestyle(), 
                        linewidth=line.get_linewidth(), 
                        markersize=line.get_markersize(),
                        alpha=line.get_alpha() or 0.75,
                        zorder=3
                    )

    plt.suptitle(f"Optimization Levels Comparison: {benchmark_name} ({backend_id})", fontsize=13, y=0.98)
    plt.tight_layout()
    plt.show()

    return fig_combined, axs_combined



# New implementation of the benchmark loop --------------------------------

# Benchmark application settings
app_args = dict(
    min_qubits = 2,
    max_qubits = 8,
    skip_qubits = 1,
    max_circuits = 3,
    num_shots = 100,
) 

# Execution settings - for QASM simulator backend - default
exec_args = dict(
    # backend_id = "qasm_simulator",
    backend_id = "fake_sherbrooke",  # fake backend for testing
    exec_options = {"optimization_level": 2, "device": "CPU", "simulation_method": "statevector", "nonesense": "value"},                                       # leave current noise setting unchanged
)

exec_args = dict(
    backend_id = "statevector_simulator",  # fake backend for testing
    exec_options = {"optimization_level": 2, "device": "CPU"}
)

# Loop ------------------------------------------------------------------------------

# for the mc benchmark
MIN_STATE_QUBITS = 1

benchmark_specific_configs = [
    {"module": ae_benchmark, "args": {"num_state_qubits": 1, "api": None}},  # Uses defaults
    {"module": bv_benchmark, "args": {"method": 1}},
    {"module": dj_benchmark, "args": {"api": None}},  # Uses defaults
    {"module": grovers_benchmark, "args": {"use_mcx_shim": False, "api": None}},  # Uses defaults
    {"module": hamiltonian_simulation_benchmark, "args": {"method": 1, "hamiltonian": "heisenberg", "use_XX_YY_ZZ_gates": False, "random_pauli_flag": False, "init_state": None, "K": None, "t": None, "api": None}},  # Uses defaults
    {"module": hhl_benchmark, "args": {"method": 1, "use_best_widths": None, "min_register_qubits": 1, "min_input_qubits": None, "max_input_qubits": None, "min_clock_qubits": None, "max_clock_qubits": None, "api": None}},  # Uses defaults
    {"module": hs_benchmark, "args": {"method": 1, "input_value": None, "api": None,}},  # Uses defaults
    {"module": mc_benchmark, "args": {"method": 2, "epsilon": 0.05, "degree": 2, "num_state_qubits": MIN_STATE_QUBITS, "api": None,}},  # Uses defaults
    {"module": pe_benchmark, "args": {"use_midcircuit_measurement": False, "init_phase": None, "api": None}},  # Uses defaults
    {"module": qft_benchmark, "args": {"method": 1, "use_midcircuit_measurement": False, "input_value": None, "api": None}},  # Uses defaults
    {"module": shors_benchmark, "args": {"method": 1, "api": None}},  # Uses defaults. TODO: shors_benchmark does not contain the argument "skip_qubits" in its get_circuits() function
    {"module": vqe_benchmark, "args": {"method": 1, "api": None}}  # Uses defaults
]


benchmarks = [bv_benchmark, dj_benchmark, ae_benchmark, grovers_benchmark, hamiltonian_simulation_benchmark, hhl_benchmark, hs_benchmark, mc_benchmark, pe_benchmark, qft_benchmark, shors_benchmark, vqe_benchmark]
# fake_backend_ids = ["fake_sherbrooke", "fake_auckland", "fake_aachen"]  # TODO: there are some fake backends in "https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/fake-provider-fake-auckland#qiskit_ibm_runtime.fake_provider" that still need the prefix "v2" to be added to the backend name (like fake_kolkata). The source code does not yet take this into account
# fake_backend_ids = ["statevector_simulator"]
fake_backend_ids = ["fake_miami"]  
optimization_levels = [0, 1, 2, 3]




for backend_id in fake_backend_ids:
    print(f"\n[*] Running on backend: {backend_id}")
    exec_args["backend_id"] = backend_id

    for benchmark in benchmarks:
        print(f"\n   [*] Running benchmark: {benchmark.__name__}")

        # List to store figures for each optimization level of this benchmark
        optimization_figures_and_axes = []

        for optimization_level in optimization_levels:
            print(f"\n      [*] Optimization level: {optimization_level}")
            
            # Update execution options dictionary
            exec_args["exec_options"]["optimization_level"] = optimization_level  
            
            # Set data_suffix to create subdirectories
            metrics.data_suffix = f"/opt_lvl{optimization_level}"

            # Disable showing plots during benchmark execution
            metrics.show_plot_images = False  

            # Ensure the parent directories exist so Python's open() doesn't fail
            os.makedirs(f"__data/DATA-{backend_id}", exist_ok=True)

            ############ test
            metrics.do_app_charts_with_all_metrics = True  # TODO: this does not work, because the function plot_all_app_metrics() is not called in the current "run" function. We need to implement our own "run" function to satisfy the conditions and specifications of our new functionalities and objectives. Things missing in the current "run" function:
            ############ test

            print(exec_args)
            # Run the benchmark
            benchmark.run(**app_args, **exec_args, draw_circuits=False)
            # fig, axes = get_plt_objects(storage_type='bar')  # Retrieve the figure and axes from the plot_metrics function
            # fig, axes = get_plt_objects(storage_type='volumetric')  # Retrieve the figure and axes from the plot_metrics function
            # optimization_figures_and_axes.append((fig, axes))

        # print(f"Optimization figures for {backend_id}: {optimization_figures_and_axes}")
        # combined_fig, combined_axs = combine_optimization_plots(
        #         optimization_figures_and_axes, 
        #         optimization_levels, 
        #         benchmark.__name__, 
        #         backend_id
        #     )


# TODO: we still have to take into account the specific arguments for each benchmark, as they may have different required parameters.
# TODO: Implement a function that saves the fig, axis from the plot_metrics function 

# Extra: Implement the benchmarks in parallel using multiprocessing to save time.


# Implement script to extract the information from the json files that we want. For example


# add the metric: avg_tr_n2qs to the plots (for the bar chars)
# learn how exactly the metrics work
# Think about placing the plots one next to the other to compare optimization levels


# Idea: Implement our own "run" function to satisfy the conditions and specifications of our new functionalities and objectives
# Things missing in the current "run" function: 
#  1. We want to set do_2qs = True, but in metrics.py inside the plot_metrics function, the variable do_2qs is set to False. The only possibility to set it to True is through the argument "filter" which is passed to the plot_metrics function. However, the "filter" argument is not passed to the plot_metrics function in the current "run" function.