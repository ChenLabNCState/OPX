"""
    POWER RABI STATE TOMOGRAPHY

Sweeps the x180 pulse amplitude and performs full single-qubit state tomography
(X, Y, Z projections) at each amplitude point. This maps out how the Bloch vector
evolves through the Rabi oscillation.

Prerequisites:
    - Completed standard power Rabi calibration (08_power_rabi_Pe_plot.py)
    - Calibrated IQ blobs and ge_threshold_q1
    - Calibrated tomography axis rotation angle (frame_rotation_2pi value for case_(0))
"""

from qm.qua import *
from qm import QuantumMachinesManager, SimulationConfig
from qua_libs_core.telemetry import (
    start_qca_telemetry,
    trace_execute,
    trace_fetching,
    trace_get_simulated_samples,
    trace_open_qm,
    trace_qmm,
    trace_simulate,
)
from qualang_tools.results import progress_counter, fetching_tool
from qualang_tools.loops import from_array
from qualang_tools.results.data_handler import DataHandler
from qualang_tools.plot import interrupt_on_close
from macros import readout_macro
from configuration_s0 import *
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

##################
#   Parameters   #
##################
n_avg = 400

# Same amplitude sweep as your power Rabi
a_min = 0.0
a_max = 1.0
n_a   = 101
amplitudes = np.linspace(a_min, a_max, n_a)

# Tomography X-axis rotation — calibrated value from your system
# (found to be -0.08 turns for your hardware)
tomo_x_rotation = -0.12

save_data_dict = {
    "n_avg": n_avg,
    "amplitudes": amplitudes,
    "config": config,
}

telemetry = start_qca_telemetry(__file__, params=save_data_dict)

###################
# The QUA program #
###################
with program() as power_rabi_tomo:
    n     = declare(int)
    a     = declare(fixed)
    c     = declare(int)
    state = declare(bool)
    state_st = declare_stream()
    n_st     = declare_stream()

    with for_(n, 0, n < n_avg, n + 1):
        with for_(*from_array(a, amplitudes)):
            with for_(c, 0, c <= 2, c + 1):

                # Thermalization — reset both elements before each basis measurement
                wait(thermalization_time * u.ns, "q1_xy", "rr1")

                # State preparation: play x180 at variable amplitude
                # This is the Rabi drive whose state we are tomographing
                play("x180" * amp(a), "q1_xy")

                # Tomography pre-rotation + measurement
                with switch_(c):

                    with case_(0):   # X basis: Ry(-π/2) maps X → Z
                        frame_rotation_2pi(tomo_x_rotation, "q1_xy")
                        play("x90", "q1_xy")
                        frame_rotation_2pi(-tomo_x_rotation, "q1_xy")
                        align("q1_xy", "rr1")
                        state, _, _ = readout_macro(
                            threshold=ge_threshold_q1, state=state)
                        wait(thermalization_time * u.ns, "rr1")
                        save(state, state_st)

                    with case_(1):   # Y basis: Rx(+π/2) maps Y → Z
                        play("x90", "q1_xy")
                        align("q1_xy", "rr1")
                        state, _, _ = readout_macro(
                            threshold=ge_threshold_q1, state=state)
                        wait(thermalization_time * u.ns, "rr1")
                        save(state, state_st)

                    with case_(2):   # Z basis: no pre-rotation
                        wait(pi2_len // 4, "q1_xy")
                        align("q1_xy", "rr1")
                        state, _, _ = readout_macro(
                            threshold=ge_threshold_q1, state=state)
                        wait(thermalization_time * u.ns, "rr1")
                        save(state, state_st)

        save(n, n_st)

    with stream_processing():
        # Result shape after processing: (n_a, 3) — one Bloch vector per amplitude
        state_st.boolean_to_int().buffer(3).buffer(n_a).average().save("tomo")
        n_st.save("iteration")

#####################################
#  Open Communication with the QOP  #
#####################################
qmm = trace_qmm(QuantumMachinesManager)(
    host=qop_ip, port=qop_port, cluster_name=cluster_name)

###########################
# Run or Simulate Program #
###########################
simulate = False

if simulate:
    simulation_config = SimulationConfig(duration=10_000)
    job = trace_simulate(qmm.simulate)(config, power_rabi_tomo, simulation_config)
    samples = trace_get_simulated_samples(job.get_simulated_samples)()
    samples.con1.plot()
else:
    qm  = trace_open_qm(qmm.open_qm)(config)
    job = trace_execute(qm.execute)(power_rabi_tomo)
    results = trace_fetching(fetching_tool)(
        job, data_list=["tomo", "iteration"], mode="live")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    interrupt_on_close(fig, job)
    amp_axis = amplitudes * pi_amp_q1

    while results.is_processing():
        tomo, iteration = results.fetch_all()
        progress_counter(iteration, n_avg, start_time=results.get_start_time())

        # tomo shape: (n_a, 3), columns = [X_raw, Y_raw, Z_raw]
        # Convert P(|e>) → Bloch component: 0→+1, 1→-1
        bloch = -2 * (tomo - 0.5)   # shape (n_a, 3)

        for ax, component, label, color in zip(
            axes,
            [bloch[:, 0], bloch[:, 1], bloch[:, 2]],
            ["⟨X⟩", "⟨Y⟩", "⟨Z⟩"],
            ["steelblue", "darkorange", "green"],
        ):
            ax.cla()
            ax.plot(amp_axis, component, ".", color=color)
            ax.set_ylabel(label, fontsize=12)
            ax.set_ylim(-1.1, 1.1)
            ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Rabi pulse amplitude [V]")
        fig.suptitle(f"Power Rabi — State Tomography, frame_rot_2pi:{tomo_x_rotation}")
        plt.tight_layout()
        plt.pause(0.1)
    

    plt.show()

    # ── Post-processing ──────────────────────────────────────────────────
    bloch = -2 * (tomo - 0.5)   # final converged result, shape (n_a, 3)
    r_x, r_y, r_z = bloch[:, 0], bloch[:, 1], bloch[:, 2]
    r_mag = np.sqrt(r_x**2 + r_y**2 + r_z**2)

    # Reconstruct density matrix at each amplitude point
    sx = np.array([[0, 1],  [1,  0]])
    sy = np.array([[0, -1j],[1j, 0]])
    sz = np.array([[1, 0],  [0, -1]])
    I2 = np.eye(2)

    rho_all = np.array([
        0.5 * (I2 + rx*sx + ry*sy + rz*sz)
        for rx, ry, rz in zip(r_x, r_y, r_z)
    ])   # shape (n_a, 2, 2)

    # ── Summary plot: Bloch vector magnitude (purity) ────────────────────
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(amp_axis, r_mag, "k.", label="|r|")
    ax2.axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="Pure state")
    ax2.set_xlabel("Rabi pulse amplitude [V]")
    ax2.set_ylabel("|r| (purity proxy)")
    ax2.set_ylim(0, 1.6)
    ax2.legend()
    ax2.set_title("Bloch vector magnitude vs Rabi amplitude")
    plt.tight_layout()
    plt.show()

    # Print density matrices at key points
    pi_idx  = np.argmax(r_z * -1)   # amplitude where Pe is maximum (≈ π pulse)
    pi2_idx = np.argmin(np.abs(r_z))  # amplitude where Pz ≈ 0 (≈ π/2 pulse)

    print(f"\nAt π/2 amplitude ({amp_axis[pi2_idx]:.4f} V):")
    print(f"  Bloch: ({r_x[pi2_idx]:.3f}, {r_y[pi2_idx]:.3f}, {r_z[pi2_idx]:.3f})")
    print(f"  ρ =\n{rho_all[pi2_idx]}")

    print(f"\nAt π amplitude ({amp_axis[pi_idx]:.4f} V):")
    print(f"  Bloch: ({r_x[pi_idx]:.3f}, {r_y[pi_idx]:.3f}, {r_z[pi_idx]:.3f})")
    print(f"  ρ =\n{rho_all[pi_idx]}")

    # # ── Save ─────────────────────────────────────────────────────────────
    # script_name = Path(__file__).name
    # data_handler = DataHandler(root_data_folder=save_dir)
    # save_data_dict.update({
    #     "tomo_data": tomo,
    #     "bloch": bloch,
    #     "rho_all": rho_all,
    # })
    # data_handler.additional_files = {
    #     script_name: script_name,
    #     **default_additional_files,
    # }
    # data_handler.save_data(
    #     data=save_data_dict,
    #     name="_".join(script_name.split("_")[1:]).split(".")[0],
    # )

telemetry.end()