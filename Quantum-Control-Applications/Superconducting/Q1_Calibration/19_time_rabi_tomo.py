"""
        TIME RABI — STATE TOMOGRAPHY

Sweeps the x180 pulse duration and performs full single-qubit state tomography
(X, Y, Z projections) at each duration point. Maps out how the Bloch vector
evolves through the time Rabi oscillation.

Prerequisites:
    - Having found the resonance frequency of the resonator coupled to the qubit (resonator_spectroscopy).
    - Having calibrated the IQ mixer connected to the qubit drive line.
    - Having found the rough qubit frequency and pi pulse amplitude (power_rabi).
    - Having calibrated the IQ blobs and ge_threshold_q1.
    - Having calibrated the tomography X-axis rotation angle (tomo_x_rotation).

Next steps:
    - Update pi_len in the configuration with the fitted pi pulse duration.
"""

from qm import QuantumMachinesManager
from qua_libs_core.telemetry import (
    start_qca_telemetry,
    trace_execute,
    trace_fetching,
    trace_get_simulated_samples,
    trace_open_qm,
    trace_qmm,
    trace_simulate,
)
from qm.qua import *
from qm import SimulationConfig
from configuration_s0 import *
import matplotlib.pyplot as plt
from qualang_tools.loops import from_array
from qualang_tools.results import fetching_tool, progress_counter
from qualang_tools.results.data_handler import DataHandler
from qualang_tools.plot import interrupt_on_close
from macros import readout_macro
import numpy as np
from pathlib import Path

##################
#   Parameters   #
##################

# Duration sweep — same range as your time Rabi (clock cycles, 1 cycle = 4 ns)
times = np.arange(4, 400, 4)   # clock cycles
times_ns = 4 * times            # nanoseconds, for plotting

n_avg = 500

# Tomography X-axis rotation — calibrated value for your hardware
tomo_x_rotation = -0.25

save_data_dict = {
    "n_avg":   n_avg,
    "times":   times,
    "config":  config,
}

telemetry = start_qca_telemetry(__file__, params=save_data_dict)

###################
# The QUA program #
###################
with program() as time_rabi_tomo:
    n        = declare(int)
    t        = declare(int)
    c        = declare(int)
    state    = declare(bool)
    state_st = declare_stream()
    n_st     = declare_stream()

    with for_(n, 0, n < n_avg, n + 1):
        with for_(*from_array(t, times)):
            with for_(c, 0, c <= 2, c + 1):

                # Thermalization — reset both elements before each basis measurement
                wait(thermalization_time * u.ns, "q1_xy", "rr1")

                # State preparation: time Rabi drive at variable duration
                play("x180_sq", "q1_xy", duration=t)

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

                    with case_(2):   # Z basis: no pre-rotation, pad timing
                        wait(pi2_len // 4, "q1_xy")
                        align("q1_xy", "rr1")
                        state, _, _ = readout_macro(
                            threshold=ge_threshold_q1, state=state)
                        wait(thermalization_time * u.ns, "rr1")
                        save(state, state_st)

        save(n, n_st)

    with stream_processing():
        # tomo shape after processing: (len(times), 3)
        # buffer(3)         → group [X, Y, Z] per duration point
        # buffer(len(times))→ group all duration points per averaging shot
        # .average()        → average over n_avg shots
        state_st.boolean_to_int().buffer(3).buffer(len(times)).average().save("tomo")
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
    job     = trace_simulate(qmm.simulate)(config, time_rabi_tomo, simulation_config)
    samples = trace_get_simulated_samples(job.get_simulated_samples)()
    samples.con1.plot()
    waveform_report = job.get_simulated_waveform_report()
    waveform_report.create_plot(
        samples, plot=True, save_path=str(Path(__file__).resolve()))

else:
    qm  = trace_open_qm(qmm.open_qm)(config)
    job = trace_execute(qm.execute)(time_rabi_tomo)

    results = trace_fetching(fetching_tool)(
        job, data_list=["tomo", "iteration"], mode="live")

    fig, axes = plt.subplots(3, 1, figsize=(10,8), sharex=True)
    interrupt_on_close(fig, job)

    while results.is_processing():
        tomo, iteration = results.fetch_all()
        progress_counter(iteration, n_avg, start_time=results.get_start_time())

        # tomo shape: (len(times), 3)
        # Convert P(|e>) → Bloch component: 0 → +1, 1 → -1
        bloch = -2 * (tomo - 0.5)

        r_x   = bloch[:, 0]
        r_y   = bloch[:, 1]
        r_z   = bloch[:, 2]
        #r_mag = np.sqrt(r_x**2 + r_y**2 + r_z**2)

        for ax, data, label, color in zip(
            axes,
            #[r_x, r_y, r_z, r_mag],
            [r_x, r_y, r_z],
            #["⟨X⟩", "⟨Y⟩", "⟨Z⟩", "|r|"],
            ["⟨X⟩", "⟨Y⟩", "⟨Z⟩"],
            #["steelblue", "darkorange", "green", "black"],
            ["steelblue", "darkorange", "green"],
        ):
            ax.cla()
            ax.plot(times_ns, data, ".", color=color, markersize=4)
            ax.set_ylabel(label, fontsize=12)
            ax.set_ylim(-1.15, 1.15)
            ax.axhline(0,    color="gray", linewidth=0.5, linestyle="--")
            ax.axhline( 1.0, color="gray", linewidth=0.5, linestyle=":")
            ax.axhline(-1.0, color="gray", linewidth=0.5, linestyle=":")
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Qubit pulse duration [ns]", fontsize=12)
        fig.suptitle(f"Time Rabi — State Tomography, frame_rot_2pi: {tomo_x_rotation}, n ={n_avg}", fontsize=12)
        plt.tight_layout()
        plt.pause(1.0)

    plt.show()

    # ── Post-processing ──────────────────────────────────────────────────
    bloch = -2 * (tomo - 0.5)
    r_x, r_y, r_z = bloch[:, 0], bloch[:, 1], bloch[:, 2]
    r_mag = np.sqrt(r_x**2 + r_y**2 + r_z**2)

    # Reconstruct density matrix at each time point
    sx = np.array([[0,  1 ], [1,   0]])
    sy = np.array([[0, -1j], [1j,  0]])
    sz = np.array([[1,  0 ], [0,  -1]])
    I2 = np.eye(2)

    rho_all = np.array([
        0.5 * (I2 + rx*sx + ry*sy + rz*sz)
        for rx, ry, rz in zip(r_x, r_y, r_z)
    ])   # shape (len(times), 2, 2)

    purity = np.array([np.trace(rho_all[i] @ rho_all[i]).real
                       for i in range(len(times))])

    # Find pi and pi/2 pulse durations from ⟨Z⟩ crossings
    # Skip short-pulse nonlinear region (first ~50 ns)
    mask      = times_ns >= 50
    t_clean   = times_ns[mask]
    rz_clean  = r_z[mask]

    pi_idx   = np.argmin(rz_clean)
    pi_dur   = t_clean[pi_idx]

    crossings = np.where(np.diff(np.sign(rz_clean)))[0]
    if len(crossings) > 0:
        idx = crossings[0]
        t0, t1 = t_clean[idx], t_clean[idx + 1]
        z0, z1 = rz_clean[idx], rz_clean[idx + 1]
        pi2_dur = t0 + (0 - z0) * (t1 - t0) / (z1 - z0)
    else:
        pi2_dur = None

    print(f"\nπ   duration : {pi_dur:.1f} ns")
    if pi2_dur is not None:
        print(f"π/2 duration : {pi2_dur:.1f} ns")
    print("\nConfig update:")
    print(f"  pi_len  = {int(round(pi_dur / 4)) * 4}   # ns (rounded to multiple of 4)")
    if pi2_dur is not None:
        print(f"  pi2_len = {int(round(pi2_dur / 4)) * 4}   # ns (rounded to multiple of 4)")

    # Summary plot
    fig2, axes2 = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    axes2[0].plot(times_ns, r_z, "g.", markersize=4, label="⟨Z⟩")
    axes2[0].plot(times_ns, r_x, "b.", markersize=4, label="⟨X⟩")
    axes2[0].plot(times_ns, r_y, ".", color="darkorange", markersize=4, label="⟨Y⟩")
    axes2[0].axhline(0, color="gray", linewidth=0.5, linestyle="--")
    if pi2_dur is not None:
        axes2[0].axvline(pi2_dur, color="orange", linestyle="--", alpha=0.8,
                         label=f"π/2 = {pi2_dur:.1f} ns")
    axes2[0].axvline(pi_dur, color="red", linestyle="--", alpha=0.8,
                     label=f"π = {pi_dur:.1f} ns")
    axes2[0].set_ylabel("Bloch components", fontsize=12)
    axes2[0].set_ylim(-1.15, 1.15)
    axes2[0].legend(fontsize=9)
    axes2[0].grid(True, alpha=0.3)

    axes2[1].plot(times_ns, r_mag, "k.", markersize=4, label="|r|")
    axes2[1].plot(times_ns, purity, "m.", markersize=4, label="Tr(ρ²)")
    axes2[1].axhline(1.0, color="gray", linestyle="--", alpha=0.5)
    axes2[1].set_xlabel("Qubit pulse duration [ns]", fontsize=12)
    axes2[1].set_ylabel("Purity", fontsize=12)
    axes2[1].set_ylim(0, 1.3)
    axes2[1].legend(fontsize=9)
    axes2[1].grid(True, alpha=0.3)

    fig2.suptitle("Time Rabi — State Tomography Summary", fontsize=14)
    plt.tight_layout()
    plt.show()

    # # ── Save ─────────────────────────────────────────────────────────────
    # script_name  = Path(__file__).name
    # data_handler = DataHandler(root_data_folder=save_dir)
    # save_data_dict.update({
    #     "tomo_raw": tomo,
    #     "bloch":    bloch,
    #     "rho_all":  rho_all,
    #     "purity":   purity,
    #     "times_ns": times_ns,
    # })
    # data_handler.additional_files = {
    #     script_name: script_name,
    #     **default_additional_files,
    # }
    # data_handler.save_data(
    #     data=save_data_dict,
    #     name="_".join(script_name.split("_")[1:]).split(".")[0],
    # )

    qm.close()

telemetry.end()
