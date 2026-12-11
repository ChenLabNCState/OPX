"""
    TWO-PHOTON PUMPING - TIME DOMAIN
    |g,0> -> |e,0> via two-photon process
    
    Fix epsilon at two-photon resonance, sweep drive length
    Expect: population rises from |g> and saturates at steady state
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
# Parameters
# =============================================================
n_avg             = 500

# Fixed detuning and epsilon parked at resonance
delta             = 10.0    # MHz
epsilon_fixed     = -15.71   # MHz - park at two-photon resonance peak

# Cavity drive IF: f_cav_g - delta
cav_drive_IF      = resonator_IF_q1 - delta * u.MHz

# Qubit two-photon base IF: f_ge + delta + epsilon_fixed
qubit_2ph_fixed_IF = qubit_IF_q1 + delta * u.MHz + epsilon_fixed * u.MHz

# Drive length sweep
drive_len_start   = 4      # ns
drive_len_stop    = 10000    # ns = 50 us
drive_len_step    = 50     # ns
drive_lengths     = np.arange(drive_len_start, drive_len_stop + drive_len_step, drive_len_step)

# Amplitudes
cav_amp           = 0.2
qubit_2ph_amp     = 0.2

# =============================================================
# Add elements to config
# =============================================================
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

config["mixers"]["mixer_resonator"].append({
    "intermediate_frequency": cav_drive_IF,
    "lo_frequency": resonator_LO,
    "correction": IQ_imbalance(mixer_resonator_g_q1, mixer_resonator_phi_q1),
})

# Note: pulse length is swept in QUA using play(..., duration=)
# so we define the waveforms with amplitude only
config["pulses"]["cav_pump_pulse"] = {
    "operation": "control",
    "length": 16,          # minimum length in ns, overridden by duration= in play()
    "waveforms": {
        "I": "cav_pump_wf",
        "Q": "zero_wf",
    },
}

config["waveforms"]["cav_pump_wf"] = {
    "type": "constant",
    "sample": cav_amp,
}

config["pulses"]["two_photon_qubit_pulse"] = {
    "operation": "control",
    "length": 16,          # minimum length, overridden by duration= in play()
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

# =============================================================
# QUA program
# =============================================================
with program() as two_photon_time_domain:

    # ── QUA variables ─────────────────────────────────────────
    n          = declare(int)
    drive_len  = declare(int)       # swept drive length in ns
    I          = declare(fixed)
    Q          = declare(fixed)
    I_st       = declare_stream()
    Q_st       = declare_stream()
    n_st       = declare_stream()
    state     = declare(bool)
    state_int = declare(int)
    state_st  = declare_stream()

    # Fix qubit drive frequency at resonance
    #update_frequency("q1_xy", qubit_2ph_fixed_IF)

    with for_(n, 0, n < n_avg, n + 1):
        with for_(*from_array(drive_len, drive_lengths)):

            update_frequency("q1_xy", qubit_IF_q1)  # Necessary!!!

            play("x180", "q1_xy")
            align()

                    # Update qubit drive frequency: f_ge + delta + epsilon
            #frame_rotation_2pi(0.5, "q1_xy")
            update_frequency("q1_xy", qubit_2ph_fixed_IF)
            

            # ── Simultaneous two-photon drive ─────────────────
            # duration in clock cycles (4 ns each)
            play("cav_pump",   "cav_drive",  duration=drive_len )
            play("two_photon", "q1_xy",      duration=drive_len )

            # ── Wait for q1_xy then readout ───────────────────
            align("q1_xy", "rr1")

            # ── Readout ───────────────────────────────────────
            measure(
                "readout",
                "rr1",
                None,
                dual_demod.full("rotated_cos", "rotated_sin", I),
                dual_demod.full("rotated_minus_sin", "rotated_cos", Q),
            )

            # ── Thermalization ────────────────────────────────
            wait(thermalization_time, "rr1")

            # ── Save ──────────────────────────────────────────
            assign(state, I > ge_threshold_q1)
            assign(state_int, Cast.unsafe_cast_int(state))
            save(I, I_st)
            save(Q, Q_st)
            save(state_int, state_st)


        save(n, n_st)

    with stream_processing():
        I_st.buffer(len(drive_lengths)).average().save("I")
        Q_st.buffer(len(drive_lengths)).average().save("Q")
        state_st.buffer(len(drive_lengths)).average().save("Pe")
        n_st.save("iteration")

# =============================================================
# Open QM and run
# =============================================================
qmm = QuantumMachinesManager(host=qop_ip, port=qop_port, cluster_name=cluster_name)

simulate = False

if simulate:
    simulation_config = SimulationConfig(duration=100_000)
    job     = qmm.simulate(config, two_photon_time_domain, simulation_config)
    samples = job.get_simulated_samples()
    samples.con1.plot()
    waveform_report = job.get_simulated_waveform_report()
    waveform_report.create_plot(samples, plot=True, save_path=str(Path(__file__).resolve()))

else:
    qm  = qmm.open_qm(config)
    job = qm.execute(two_photon_time_domain)

    results = fetching_tool(job, data_list=["I", "Q","Pe", "iteration"], mode="live")

    fig = plt.figure(figsize=(10, 7))
    interrupt_on_close(fig, job)

    while results.is_processing():
        I_res, Q_res, Pe, iteration = results.fetch_all()

        S     = u.demod2volts(I_res + 1j * Q_res, readout_len)
        R     = np.abs(S)
        phase = np.angle(S)

        # Drive length axis in us
        drive_len_us = drive_lengths*4 / 1e3

        progress_counter(iteration, n_avg, start_time=results.get_start_time())

        plt.suptitle(
            f"Two-Photon Damping Time Domain | "
            f"delta={delta} MHz, epsilon={epsilon_fixed} MHz, "
            f"cav_amp={cav_amp}, qubit_amp={qubit_2ph_amp}"
        )

        plt.subplot(311)
        plt.cla()
        plt.plot(drive_len_us, I_res, "o-")
        plt.ylabel("I [a.u.]")

        plt.subplot(312)
        plt.cla()
        plt.plot(drive_len_us, Q_res, "o-")
        plt.ylabel("Q [a.u.]")

        plt.subplot(313)
        plt.cla()
        plt.plot(drive_len_us, Pe, "o-", color="green")
        plt.xlabel("Drive Length (us)")
        plt.ylabel("$P_e$")

        plt.tight_layout()
        plt.pause(0.1)

    plt.show()

    # # ── Save results ──────────────────────────────────────────
    # script_name = Path(__file__).name
    # save_data_dict = {
    #     "n_avg":            n_avg,
    #     "delta_MHz":        delta,
    #     "epsilon_MHz":      epsilon_fixed,
    #     "drive_lengths_ns": drive_lengths,
    #     "I_data":           I_res,
    #     "Q_data":           Q_res,
    #     "config":           config,
    # }
    # from qualang_tools.results.data_handler import DataHandler
    # data_handler = DataHandler(root_data_folder=save_dir)
    # data_handler.save_data(data=save_data_dict, name="two_photon_pumping_time_domain")