"""
    TWO-PHOTON TRANSITION SPECTROSCOPY (PUMPING DIRECTION)
    |g,0> -> |e,0> via two-photon process
    
    Cavity drive:  f_cav_g - delta        (element: "cav_drive")
    Qubit drive:   f_ge + delta + epsilon  (element: "q1_xy", sweep epsilon)
    Both drives sent simultaneously.
    
    Sweep: epsilon (additional qubit drive detuning) to find two-photon resonance
    
    Prerequisites:
        - Calibrated resonator IF and readout rotation angle (rotation_angle_q1)
        - Calibrated qubit frequency (qubit_IF_q1)
        - Measured dressed cavity frequency f_cav_g
        - Known dispersive shift delta
"""

from qm.qua import *
from qm import QuantumMachinesManager
from qm import SimulationConfig
from qualang_tools.results import progress_counter, fetching_tool
from qualang_tools.plot import interrupt_on_close
from qualang_tools.loops import from_array
from qualang_tools.units import unit
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from configuration_s0 import *



# =============================================================
# Add two-photon experiment elements to config
# =============================================================
# Physical frequencies (MHz)
#f_cav_g       = 6568.0   # MHz - dressed cavity freq when qubit in |g>
delta         = 10.0     # MHz - fixed detuning
drive_len     = 20 * u.us  # ns - two-photon drive length (same for both)
cav_amp       = 0.2      # V  - cavity pump amplitude (low power)
qubit_2ph_amp = 0.2      # V  - qubit drive amplitude for two-photon

# Cavity drive IF:
# LO is resonator_LO = 6.5 GHz
# f_cav_drive = f_cav_g - delta = 6568.0 - 10.0 = 6558.0 MHz
# IF_cav_drive = f_cav_drive - resonator_LO = 6558.0 - 6500.0 = 58.0 MHz
cav_drive_IF  =  resonator_IF_q1 - delta*u.MHz                       #int((f_cav_g - delta - resonator_LO / u.MHz) * u.MHz)

# Qubit drive base IF for two-photon:
# Base: f_ge + delta = qubit_IF_q1 + delta (in IF space, relative to qubit LO)
# epsilon is swept as an additional IF update in QUA
qubit_2ph_base_IF = qubit_IF_q1 + delta * u.MHz

# Add cavity drive element to config (uses same readout mixInputs, different IF)
config["elements"]["cav_drive"] = {
    "mixInputs": {
        "I": ("con1", 5),
        "Q": ("con1", 6),
        "lo_frequency": resonator_LO,
        "mixer": "mixer_resonator",
    },
    "intermediate_frequency": cav_drive_IF,
    "operations": {
        "cav_pump": "cav_pump_pulse",
    },
}

# Add cavity pump pulse to config
config["pulses"]["cav_pump_pulse"] = {
    "operation": "control",
    "length": drive_len,
    "waveforms": {
        "I": "cav_pump_wf",
        "Q": "zero_wf",
    },
}

# Add cavity pump waveform
config["waveforms"]["cav_pump_wf"] = {
    "type": "constant",
    "sample": cav_amp,
}

# Add two-photon qubit drive pulse to q1_xy operations
# Uses same q1_xy element but with updated IF and longer duration
config["pulses"]["two_photon_qubit_pulse"] = {
    "operation": "control",
    "length": drive_len,
    "waveforms": {
        "single": "two_photon_qubit_wf",
    },
    "digital_marker": "ON",
}

config["waveforms"]["two_photon_qubit_wf"] = {
    "type": "constant",
    "sample": qubit_2ph_amp,
}

config["elements"]["q1_xy"]["operations"]["two_photon"] = "two_photon_qubit_pulse"

# Also add mixer entry for cav_drive IF
config["mixers"]["mixer_resonator"].append({
    "intermediate_frequency": cav_drive_IF,
    "lo_frequency": resonator_LO,
    "correction": IQ_imbalance(mixer_resonator_g_q1, mixer_resonator_phi_q1),
})

# =============================================================
# Sweep parameters
# =============================================================
n_avg         = 500


# Epsilon sweep: additional detuning on qubit drive
# In IF space: qubit drive IF = qubit_2ph_base_IF + epsilon
epsilon_start = -20 * u.MHz
epsilon_stop  = -5 * u.MHz
epsilon_step  = 100 * u.kHz
epsilons      = np.arange(epsilon_start, epsilon_stop + epsilon_step, epsilon_step)

# =============================================================
# QUA program
# =============================================================
with program() as two_photon_spec:

    # ── QUA variables ─────────────────────────────────────────
    n       = declare(int)
    epsilon = declare(int)       # swept IF detuning (Hz, integer in QUA)
    I       = declare(fixed)
    Q       = declare(fixed)
    I_st    = declare_stream()
    Q_st    = declare_stream()
    n_st    = declare_stream()
    state     = declare(bool)
    state_int = declare(int)
    state_st  = declare_stream()

    with for_(n, 0, n < n_avg, n + 1):
        with for_(*from_array(epsilon, epsilons)):
            update_frequency("q1_xy", qubit_IF_q1)  # Necessary!!!

            play("x180", "q1_xy")
            align()

                    # Update qubit drive frequency: f_ge + delta + epsilon
            #frame_rotation_2pi(0.5, "q1_xy")
            update_frequency("q1_xy", qubit_2ph_base_IF + epsilon)
            

            # ── Simultaneous two-photon drive ─────────────────────
            play("cav_pump",   "cav_drive")
            play("two_photon", "q1_xy")

            # Wait for q1_xy to finish, then start readout
            align("q1_xy", "rr1")
            #wait(wait_decay//4, "rr1") 

            # ── Readout ───────────────────────────────────────────
            measure(
                "readout",
                "rr1",
                None,
                dual_demod.full("rotated_cos", "rotated_sin", I),
                dual_demod.full("rotated_minus_sin", "rotated_cos", Q),
            )

            # ── Thermalization ────────────────────────────────────
            wait(thermalization_time, "rr1")

            # ── Save ──────────────────────────────────────────────
            assign(state, I > ge_threshold_q1)
            assign(state_int, Cast.unsafe_cast_int(state))
            save(I, I_st)
            save(Q, Q_st)
            save(state_int, state_st)


        save(n, n_st)

    
    # ── Stream processing ─────────────────────────────────────
    with stream_processing():
        I_st.buffer(len(epsilons)).average().save("I")
        Q_st.buffer(len(epsilons)).average().save("Q")
        state_st.buffer(len(epsilons)).average().save("Pe")
        n_st.save("iteration")

# =============================================================
# Open QM and run
# =============================================================
qmm = QuantumMachinesManager(host=qop_ip, port=qop_port, cluster_name=cluster_name)

simulate = False

if simulate:
    simulation_config = SimulationConfig(duration=10_000)  # clock cycles = 4 ns
    job     = qmm.simulate(config, two_photon_spec, simulation_config)
    samples = job.get_simulated_samples()
    samples.con1.plot()
    waveform_report = job.get_simulated_waveform_report()
    # Cast the waveform report to a python dictionary
    waveform_dict = waveform_report.to_dict()
    # Visualize and save the waveform report
    waveform_report.create_plot(samples, plot=True, save_path=str(Path(__file__).resolve()))

else:
    qm  = qmm.open_qm(config)
    job = qm.execute(two_photon_spec)

    results = fetching_tool(job, data_list=["I", "Q", "Pe","iteration"], mode="live")

    fig = plt.figure(figsize=(10, 6))
    interrupt_on_close(fig, job)

    while results.is_processing():
        I_res, Q_res, Pe, iteration = results.fetch_all()

        # Convert to volts
        S     = u.demod2volts(I_res + 1j * Q_res, readout_len)
        R     = np.abs(S)
        phase = np.angle(S)

        # Epsilon axis in MHz
        eps_MHz = (epsilons + qubit_2ph_base_IF) / u.MHz

        progress_counter(iteration, n_avg, start_time=results.get_start_time())

        plt.suptitle(
            f"Two-Photon Spectroscopy (Damping) | "
            f"delta={delta} MHz, "
            f"Cav_amp={cav_amp}, Qubit_amp = {qubit_2ph_amp} "
            f"drive_len={drive_len / u.us} us"
        )

        plt.subplot(311)
        plt.cla()
        plt.plot(epsilons / u.MHz, I_res, ".")
        plt.ylabel("I [a.u.]")

        plt.subplot(312)
        plt.cla()
        plt.plot(epsilons / u.MHz, Q_res, ".")
        plt.ylabel("Q [a.u.]")

        plt.subplot(313)
        plt.cla()
        plt.plot(epsilons / u.MHz, Pe, ".")
        plt.xlabel("Epsilon (MHz)")
        plt.ylabel("$P_e$")

        plt.tight_layout()
        plt.pause(0.1)
    plt.show()

    # # ── Save results ──────────────────────────────────────────
    # script_name = Path(__file__).name
    # save_data_dict = {
    #     "n_avg":          n_avg,
    #     "delta_MHz":      delta,
    #     "f_cav_g_MHz":    f_cav_g,
    #     "drive_len_us":   drive_len / u.us,
    #     "epsilons":       epsilons,
    #     "I_data":         I_res,
    #     "Q_data":         Q_res,
    #     "config":         config,
    # }
    # from qualang_tools.results.data_handler import DataHandler
    # data_handler = DataHandler(root_data_folder=save_dir)
    # data_handler.save_data(data=save_data_dict, name="two_photon_spec_pumping")