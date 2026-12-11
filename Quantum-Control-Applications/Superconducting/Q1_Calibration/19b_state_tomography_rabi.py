"""
        STATE TOMOGRAPHY OF A (TIME) RABI OSCILLATION - q1
For every Rabi drive duration t, q1 is prepared with a resonant square drive of length t and the Bloch vector is
reconstructed by measuring its projection on X, Y and Z:
    <X>: -y90 pre-rotation (maps +X -> +Z), then measure
    <Y>:  x90 pre-rotation (maps +Y -> +Z), then measure
    <Z>:  no pre-rotation, measure
For a resonant drive about X one expects  X(t) = 0,  Y(t) = -sin(W t),  Z(t) = cos(W t)  (|g> = +Z),
i.e. the Bloch vector rotates in the Y-Z plane. A non-zero X or a tilted circle means detuning or a phase error.

Prerequisites:
    - Resonator / qubit frequencies calibrated, IQ blobs rotated and ge_threshold_q1 set (09_single_IQ_blobs).
    - x90 calibrated (pi2_amp_q1). The y gates are x waveforms with the frame rotated by +90 deg (macros_single_input).

Sanity check before trusting the data (with 19_state_tomography.py, using the same pre-rotations):
    - prepare x90  -> expect (X, Y, Z) ~ (0, -1, 0)
    - prepare y90  -> expect (X, Y, Z) ~ (+1, 0, 0)
    If X comes out with the wrong sign, the qubit is probably driven by the lower sideband (LO - IF), which flips the
    sign of every frame rotation: set SIDEBAND_SIGN = -1.
"""

from qm.qua import *
from qm import QuantumMachinesManager, SimulationConfig
from qualang_tools.results import progress_counter, fetching_tool
from qualang_tools.loops import from_array
from qualang_tools.results.data_handler import DataHandler
import matplotlib.pyplot as plt
from pathlib import Path

from configuration_s0 import *
from macros import readout_macro
from macros_single_input import xy_elements, DRAG_QUADRATURE

##################
#   Parameters   #
##################
n_avg = 500
# Rabi drive: constant-amplitude square pulse, stretched to duration t (clock cycles of 4 ns, minimum 4 = 16 ns)
rabi_operation = "x180_sq"  # square pulse at pi_amp_q1 with digital marker ON
times = np.arange(4, 250, 2)  # clock cycles -> 16 ns ... ~1 us
# +1 if the qubit sits at LO + IF, -1 if it sits at LO - IF (flips the sign of the y-axis rotations)
SIDEBAND_SIGN = +1

q_main, q_drag = xy_elements("q1_xy")


def tomo_gate(gate):
    """x90 / -y90 pre-rotation on both DRAG quadratures, with the y phase corrected for the sideband."""
    operation, phase = {"x90": ("x90", 0.0), "-y90": ("-x90", 0.25)}[gate]
    phase *= SIDEBAND_SIGN
    align(q_main, q_drag)
    frame_rotation_2pi(phase, q_main)
    frame_rotation_2pi(phase + SIDEBAND_SIGN * DRAG_QUADRATURE, q_drag)
    play(operation, q_main)
    play(operation, q_drag)
    frame_rotation_2pi(-phase, q_main)
    frame_rotation_2pi(-(phase + SIDEBAND_SIGN * DRAG_QUADRATURE), q_drag)


save_data_dict = {
    "n_avg": n_avg,
    "times": times,
    "rabi_operation": rabi_operation,
    "sideband_sign": SIDEBAND_SIGN,
    "config": config,
}

###################
# The QUA program #
###################
with program() as rabi_tomography:
    n = declare(int)
    t = declare(int)
    c = declare(int)
    state = declare(bool)
    state_st = declare_stream()
    n_st = declare_stream()

    with for_(n, 0, n < n_avg, n + 1):
        with for_(*from_array(t, times)):
            with for_(c, 0, c <= 2, c + 1):
                # Start every shot with all q1 elements synchronised (after the previous thermalization)
                align(q_main, q_drag, "rr1")
                # --- State preparation: Rabi drive of duration t ---
                play(rabi_operation, q_main, duration=t)
                # --- Tomography pre-rotation ---
                with switch_(c):
                    with case_(0):  # <X>
                        tomo_gate("-y90")
                    with case_(1):  # <Y>
                        tomo_gate("x90")
                    with case_(2):  # <Z>
                        pass
                align(q_main, q_drag, "rr1")
                state, _, _ = readout_macro(threshold=ge_threshold_q1, state=state)
                wait(thermalization_time * u.ns, "rr1")
                save(state, state_st)
        save(n, n_st)

    with stream_processing():
        n_st.save("iteration")
        state_st.boolean_to_int().buffer(len(times), 3).average().save("states")

#####################################
#  Open Communication with the QOP  #
#####################################
qmm = QuantumMachinesManager(host=qop_ip, port=qop_port, cluster_name=cluster_name)

simulate = False

if simulate:
    job = qmm.simulate(config, rabi_tomography, SimulationConfig(duration=10_000))
    job.get_simulated_samples().con1.plot()
    plt.show()
else:
    qm = qmm.open_qm(config)
    job = qm.execute(rabi_tomography)
    results = fetching_tool(job, data_list=["states", "iteration"], mode="live")

    t_ns = 4 * times
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    while results.is_processing():
        states, iteration = results.fetch_all()
        progress_counter(iteration, n_avg, start_time=results.get_start_time())
        # P(e) -> <sigma> with |g> = +1, |e> = -1
        bloch = 1 - 2 * np.asarray(states)  # shape (len(times), 3) -> columns X, Y, Z
        ax1.cla()
        for k, (lbl, col) in enumerate(zip(["<X>", "<Y>", "<Z>"], ["C0", "C1", "C2"])):
            ax1.plot(t_ns, bloch[:, k], ".-", color=col, label=lbl)
        ax1.set_ylim(-1.1, 1.1)
        ax1.set_ylabel("Bloch component")
        ax1.legend(loc="upper right")
        ax1.set_title(f"Rabi tomography q1 ({iteration + 1}/{n_avg})")
        ax2.cla()
        ax2.plot(t_ns, np.linalg.norm(bloch, axis=1), "k.-")
        ax2.set_ylim(0, 1.1)
        ax2.set_ylabel("|r|  (purity proxy)")
        ax2.set_xlabel("Rabi drive duration [ns]")
        plt.tight_layout()
        plt.pause(0.5)

    # Final data
    states, iteration = results.fetch_all()
    bloch = 1 - 2 * np.asarray(states)

    # Trajectory on the Bloch sphere (BlochSpherePlot from 19_state_tomography.py could be reused here)
    fig3 = plt.figure(figsize=(6, 6))
    ax3 = fig3.add_subplot(projection="3d")
    uu, vv = np.mgrid[0 : 2 * np.pi : 60j, 0 : np.pi : 30j]
    ax3.plot_wireframe(np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv), color="0.85", lw=0.5)
    sc = ax3.scatter(bloch[:, 0], bloch[:, 1], bloch[:, 2], c=t_ns, cmap="viridis")
    ax3.plot(bloch[:, 0], bloch[:, 1], bloch[:, 2], color="0.4", lw=0.8)
    ax3.set(xlabel="X", ylabel="Y", zlabel="Z", xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), box_aspect=(1, 1, 1))
    fig3.colorbar(sc, ax=ax3, shrink=0.6, label="t [ns]")
    plt.show()

    # Density matrices (linear inversion) for every duration
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.array([[1, 0], [0, -1]])
    rho = 0.5 * (np.eye(2)[None] + bloch[:, 0, None, None] * sx + bloch[:, 1, None, None] * sy + bloch[:, 2, None, None] * sz)

    script_name = Path(__file__).name
    data_handler = DataHandler(root_data_folder=save_dir)
    save_data_dict.update({"states_data": states, "bloch": bloch, "rho_real": rho.real, "rho_imag": rho.imag})
    data_handler.additional_files = {script_name: script_name, **default_additional_files}
    data_handler.save_data(data=save_data_dict, name="state_tomography_rabi")
