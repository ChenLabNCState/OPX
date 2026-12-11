"""
        POWER RABI
The sequence consists in playing the qubit pulse (x180 or square_pi or else) and measuring the state of the resonator
for different qubit pulse amplitudes.
The experimental results are then analyzed to find the qubit pulse amplitude for the chosen duration.

Prerequisites:
    - Having found the resonance frequency of the resonator coupled to the qubit under study (resonator_spectroscopy).
    - Having calibrated the IQ mixer connected to the qubit drive line (external mixer or Octave port)
    - Having found the rough qubit frequency and pi pulse duration (rabi_chevron_duration or time_rabi).
    - Set the qubit frequency and desired pi pulse duration (x180_len) in the configuration.

Next steps before going to the next node:
    - Update the qubit pulse amplitude (x180_amp) in the configuration.

Plot population instead of Volts
"""


from qm.qua import *
from qm import QuantumMachinesManager
from qua_libs_core.telemetry import (
    start_qca_telemetry,
    trace_execute,
    trace_fetching,
    trace_fit,
    trace_get_simulated_samples,
    trace_open_qm,
    trace_qmm,
    trace_simulate,
)
from qm import SimulationConfig
from configuration_s0 import *
from qualang_tools.results import progress_counter, fetching_tool
from qualang_tools.plot import interrupt_on_close
from qualang_tools.loops import from_array
import matplotlib.pyplot as plt
from qualang_tools.results.data_handler import DataHandler
from scipy.optimize import curve_fit, brentq
import numpy as np

##################
#   Parameters   #
##################
# Parameters Definition
n_avg = 500  # The number of averages
# Pulse amplitude sweep (as a pre-factor of the qubit pulse amplitude) - must be within [-2; 2)
a_min = 0
a_max = 1.6
n_a = 101
amplitudes = np.linspace(a_min, a_max, n_a)

# Data to save
save_data_dict = {
    "n_avg": n_avg,
    "amplitudes": amplitudes,
    "config": config,
}

telemetry = start_qca_telemetry(__file__, params=save_data_dict)

###################
# The QUA program #
###################
with program() as power_rabi:
    n = declare(int)  # QUA variable for the averaging loop
    a = declare(fixed)  # QUA variable for the qubit drive amplitude pre-factor
    I = declare(fixed)  # QUA variable for the measured 'I' quadrature
    Q = declare(fixed)  # QUA variable for the measured 'Q' quadrature
    I_st = declare_stream()  # Stream for the 'I' quadrature
    Q_st = declare_stream()  # Stream for the 'Q' quadrature
    n_st = declare_stream()  # Stream for the averaging iteration 'n'
    state     = declare(bool)
    state_int = declare(int)
    state_st  = declare_stream()
    

    with for_(n, 0, n < n_avg, n + 1):  # QUA for_ loop for averaging
        with for_(*from_array(a, amplitudes)):  # QUA for_ loop for sweeping the pulse amplitude pre-factor
            # Play the qubit pulse with a variable amplitude (pre-factor to the pulse amplitude defined in the config)
            play("x180" * amp(a), "q1_xy")
            # Align the two elements to measure after playing the qubit pulse.
            align("q1_xy", "rr1")
            # Measure the state of the resonator
            # The integration weights have changed to maximize the SNR after having calibrated the IQ blobs.
            measure(
                "readout",
                "rr1",
                None,
                dual_demod.full("rotated_cos", "rotated_sin", I),
                dual_demod.full("rotated_minus_sin", "rotated_cos", Q),
            )

            # Save the 'I' & 'Q' quadratures to their respective streams
            assign(state, I > ge_threshold_q1)
            assign(state_int, Cast.unsafe_cast_int(state))
            save(I, I_st)
            save(Q, Q_st)
            save(state_int, state_st)

            # Wait for the qubit to decay to the ground state
            wait(thermalization_time * u.ns, "rr1")
        # Save the averaging iteration to get the progress bar
        save(n, n_st)

    with stream_processing():
        # Cast the data into a 1D vector, average the 1D vectors together and store the results on the OPX processor
        I_st.buffer(len(amplitudes)).average().save("I")
        Q_st.buffer(len(amplitudes)).average().save("Q")
        state_st.buffer(len(amplitudes)).average().save("Pe")
        n_st.save("iteration")

#####################################
#  Open Communication with the QOP  #
#####################################
qmm = trace_qmm(QuantumMachinesManager)(host=qop_ip, port=qop_port, cluster_name=cluster_name)

###########################
# Run or Simulate Program #
###########################
simulate = False #True #

if simulate:
    # Simulates the QUA program for the specified duration
    simulation_config = SimulationConfig(duration=10_000)  # In clock cycles = 4ns
    # Simulate blocks python until the simulation is done
    job = trace_simulate(qmm.simulate)(config, power_rabi, simulation_config)
    # Get the simulated samples
    samples = trace_get_simulated_samples(job.get_simulated_samples)()
    # Plot the simulated samples
    samples.con1.plot()
    # Get the waveform report object
    waveform_report = job.get_simulated_waveform_report()
    # Cast the waveform report to a python dictionary
    waveform_dict = waveform_report.to_dict()
    # Visualize and save the waveform report
    waveform_report.create_plot(samples, plot=True, save_path=str(Path(__file__).resolve()))
else:
    # Open the quantum machine
    qm = trace_open_qm(qmm.open_qm)(config)
    # Send the QUA program to the OPX, which compiles and executes it
    job = trace_execute(qm.execute)(power_rabi)
    # Get results from QUA program
    results = trace_fetching(fetching_tool)(job, data_list=["I", "Q","Pe", "iteration"], mode="live")
    # Live plotting
    fig = plt.figure()
    interrupt_on_close(fig, job)  # Interrupts the job when closing the figure
    while results.is_processing():
        # Fetch results
        I, Q, Pe, iteration = results.fetch_all()
        # Convert the results into Volts
        I, Q = u.demod2volts(I, readout_len), u.demod2volts(Q, readout_len)
        # Progress bar
        progress_counter(iteration, n_avg, start_time=results.get_start_time())
        # Plot results
        plt.suptitle("Power Rabi")
        plt.subplot(211)
        plt.cla()
        plt.plot(amplitudes * pi_amp_q1, Pe, ".")
        plt.ylabel("$P_e$")
        plt.subplot(212)
        plt.cla()
        plt.plot(amplitudes * pi_amp_q1, Q, ".")
        plt.xlabel("Rabi pulse amplitude [V]")
        plt.ylabel("Q quadrature [V]")
        plt.pause(0.1)
        plt.tight_layout()
    plt.show()



# =============================================================
# Extract pi and pi/2 amplitudes directly from Pe data
# =============================================================

# ── Skip initial nonlinear region ────────────────────────────

amps =  amplitudes * pi_amp_q1
mask       = amps >= 0.06
amps_clean = amps[mask]
Pe_clean   = Pe[mask]

# ── Pi amplitude: average around the peak ────────────────────
pi_idx     = np.argmax(Pe_clean)
threshold  = 0.95 * Pe_clean[pi_idx]
peak_mask  = Pe_clean >= threshold

pi_amp     = np.mean(amps_clean[peak_mask])
pi_amp_std = np.std(amps_clean[peak_mask])
pi_Pe      = np.mean(Pe_clean[peak_mask])

print(f"Pi amp     = {pi_amp:.4f} ± {pi_amp_std:.4f} V  "
      f"(avg of {peak_mask.sum()} points with P_e > {threshold:.3f})")

# ── Pi/2 amplitude: interpolated P_e = 0.5 crossing ──────────
# Search only between clean region start and pi peak
amps_before_pi = amps_clean[:pi_idx]
Pe_before_pi   = Pe_clean[:pi_idx]

crossings = np.where(np.diff(np.sign(Pe_before_pi - 0.5)))[0]

if len(crossings) == 0:
    print("WARNING: no P_e = 0.5 crossing found before pi peak")
    pi2_amp = None
else:
    idx     = crossings[0]
    a0, a1  = amps_before_pi[idx],   amps_before_pi[idx + 1]
    p0, p1  = Pe_before_pi[idx],     Pe_before_pi[idx + 1]
    pi2_amp = a0 + (0.5 - p0) * (a1 - a0) / (p1 - p0)
    print(f"Pi/2 amp   = {pi2_amp:.4f} V  (interpolated P_e = 0.5)")

# ── Print config update ───────────────────────────────────────
print("=" * 45)
print("Update in configuration_s0.py:")
print(f"  pi_amp_q1      = {pi_amp:.4f}")
print(f"  pi_half_amp_q1 = {pi2_amp:.4f}")
print("=" * 45)

# ── Plot ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(amps, Pe, 'o', color='steelblue', label='Data', zorder=3)
ax.plot(amps_clean[peak_mask], Pe_clean[peak_mask], 'o',
        color='red', markersize=8, label='Averaged peak points', zorder=4)
ax.axvline(pi_amp,  color='red',    linestyle='--', alpha=0.8,
           label=f'π amp = {pi_amp:.4f} ± {pi_amp_std:.4f} V')
ax.axvline(pi2_amp, color='orange', linestyle='--', alpha=0.8,
           label=f'π/2 amp = {pi2_amp:.4f} V')
ax.axhline(1.0,       color='gray', linestyle=':', alpha=0.5)
ax.axhline(0.5,       color='gray', linestyle=':', alpha=0.5,
           label='P_e = 0.5')
ax.axhline(threshold, color='red',  linestyle=':', alpha=0.3,
           label=f'Peak threshold = {threshold:.2f}')
ax.axvspan(0, 0.06, color='gray', alpha=0.1,
           label='Excluded nonlinear region')
ax.set_ylabel("$P_e$")
ax.set_xlabel("Rabi pulse amplitude [V]")
ax.set_ylim(-0.05, 1.15)
ax.legend(fontsize=9)
ax.set_title(
    f"Power Rabi | "
    f"$a_\pi$ = {pi_amp:.4f} ± {pi_amp_std:.4f} V, "
    f"$a_{{\pi/2}}$ = {pi2_amp:.4f} V"
)
plt.tight_layout()
plt.show()



    # Save results
    # script_name = Path(__file__).name
    # data_handler = DataHandler(root_data_folder=save_dir)
    # save_data_dict.update({"I_data": I})
    # save_data_dict.update({"Q_data": Q})
    # save_data_dict.update({"fig_live": fig})
    # data_handler.additional_files = {script_name: script_name, **default_additional_files}
    # data_handler.save_data(data=save_data_dict, name="_".join(script_name.split("_")[1:]).split(".")[0])

telemetry.end()
