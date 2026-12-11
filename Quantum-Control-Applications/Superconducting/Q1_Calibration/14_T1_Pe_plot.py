"""
        T1 MEASUREMENT
The sequence consists in putting the qubit in the excited stated by playing the x180 pulse and measuring the resonator
after a varying time. The qubit T1 is extracted by fitting the exponential decay of the measured quadratures.

Prerequisites:
    - Having found the resonance frequency of the resonator coupled to the qubit under study (resonator_spectroscopy).
    - Having calibrated qubit pi pulse (x180) by running qubit, spectroscopy, rabi_chevron, power_rabi and updated the config.
    - (optional) Having calibrated the readout (readout_frequency, amplitude, duration_optimization IQ_blobs) for better SNR.
    - Set the desired flux bias.

Next steps before going to the next node:
    - Update the qubit T1 (qubit_T1) in the configuration.
"""
from pathlib import Path
import sys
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
from qm.qua import *
from qm import SimulationConfig

import matplotlib.pyplot as plt
from qualang_tools.loops import from_array
from qualang_tools.results import fetching_tool
from qualang_tools.plot import interrupt_on_close
from qualang_tools.results import progress_counter

from qualang_tools.results.data_handler import DataHandler


# root_dir = Path(__file__).resolve().parent.parent
# sys.path.insert(0,str(root_dir))

from configuration_s0 import *
from macros import qua_declaration, multiplexed_readout

##################
#   Parameters   #
##################
# Parameters Definition
n_avg = 300
tau_min = 4  # in clock cycles
tau_max = 80_000  # in clock cycles
d_tau = 1000  # in clock cycles
t_delay = np.arange(tau_min, tau_max + 0.1, d_tau)  # Linear sweep
# t_delay = np.logspace(np.log10(tau_min), np.log10(tau_max), 29)  # Log sweep

# Data to save
save_data_dict = {
    "n_avg": n_avg,
    "t_delay": t_delay,
    "config": config,
}

telemetry = start_qca_telemetry(__file__, params=save_data_dict)

###################
# The QUA program #
###################


with program() as T1:
    n = declare(int)  # QUA variable for the averaging loop
    #a = declare(fixed)  # QUA variable for the qubit drive amplitude pre-factor
    I = declare(fixed)  # QUA variable for the measured 'I' quadrature
    Q = declare(fixed)  # QUA variable for the measured 'Q' quadrature
    state = declare(bool)  # single-shot state, true-|e>, false-|g>
    state_int = declare(int)      # integer version for streaming
    I_st = declare_stream()  # Stream for the 'I' quadrature
    Q_st = declare_stream()  # Stream for the 'Q' quadrature
    n_st = declare_stream()  # Stream for the averaging iteration 'n'
    state_st = declare_stream()
    t = declare(int)  # QUA variable for the wait time

    with for_(n, 0, n < n_avg, n + 1):
        with for_(*from_array(t, t_delay)):
                        # qubit 1
            play("x180_sq", "q1_xy")
            wait(t, "q1_xy")

            # Align the elements to measure after having waited a time "tau" after the qubit pulses.
            align()
            # Measure the state of the resonators

            measure(
                "readout",
                "rr1",
                None,
                dual_demod.full("rotated_cos", "rotated_sin", I),
                dual_demod.full("rotated_minus_sin", "rotated_cos", Q),
            )

            # ── State discrimination using threshold ──────────
            # I > ge_threshold_q1 -> |e> (True), else |g> (False)
            assign(state, I > ge_threshold_q1)
            assign(state_int, Cast.unsafe_cast_int(state))   # cast bool to int

            wait(thermalization_time* u.ns)

            save(I, I_st)
            save(Q, Q_st)
            save(state_int, state_st)

        save(n, n_st)

    with stream_processing():
        I_st.buffer(len(t_delay)).average().save("I")
        Q_st.buffer(len(t_delay)).average().save("Q")
        # Average state gives excited state population P_e directly
        state_st.buffer(len(t_delay)).average().save("Pe")
        n_st.save("iteration")




#####################################
#  Open Communication with the QOP  #
#####################################
qmm = trace_qmm(QuantumMachinesManager)(host=qop_ip, port=qop_port, cluster_name=cluster_name)

###########################
# Run or Simulate Program #
###########################

simulate = True

if simulate:
    # Simulates the QUA program for the specified duration
    simulation_config = SimulationConfig(duration=10_000)  # In clock cycles = 4ns
    # Simulate blocks python until the simulation is done
    job = trace_simulate(qmm.simulate)(config, T1, simulation_config)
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
    job = trace_execute(qm.execute)(T1)
    # Prepare the figure for live plotting
    fig = plt.figure()
    interrupt_on_close(fig, job)
    # Tool to easily fetch results from the OPX (results_handle used in it)
    #results = trace_fetching(fetching_tool)(job, ["n", "I1", "Q1", "I2", "Q2"], mode="live")
    results = trace_fetching(fetching_tool)(job, ["I", "Q", "Pe", "iteration"], mode="live")
    # results = trace_fetching(fetching_tool)(job, ["n", "I1", "Q1"], mode="live")
    # Live plotting


    while results.is_processing():
        I_res, Q_res, Pe, iteration = results.fetch_all()

        I_res, Q_res = u.demod2volts(I_res, readout_len), u.demod2volts(Q_res, readout_len)

        # S     = u.demod2volts(I_res + 1j * Q_res, readout_len)
        # R     = np.abs(S)

        progress_counter(iteration, n_avg, start_time=results.get_start_time())

        # fig = plt.figure()
        plt.suptitle("T1 measurement")

        plt.subplot(311)
        plt.cla()
        plt.plot(4 * t_delay, I_res, "o-")
        plt.ylabel("I [a.u.]")

        plt.subplot(312)
        plt.cla()
        plt.plot(4 * t_delay, Q_res, "o-")
        plt.ylabel("Q [a.u.]")

        # plt.subplot(413)
        # plt.cla()
        # plt.plot(4 * t_delay, R, "o-", color="green")
        # plt.ylabel("R [V]")

        plt.subplot(313)
        plt.cla()
        plt.plot(4 * t_delay, Pe, "o-", color="red")
        plt.axhline(1.0, color='red',  linestyle='--', alpha=0.5, label='|e> = 1')
        plt.axhline(0.0, color='blue', linestyle='--', alpha=0.5, label='|g> = 0')
        plt.ylabel("$P_e$")
        plt.xlabel("Drive Length (us)")
        plt.ylim(-0.05, 1.05)
        plt.legend()

        plt.tight_layout()
        plt.pause(0.1)
    #plt.show()

    
    # Close the quantum machines at the end in order to put all flux biases to 0 so that the fridge doesn't heat-up
    qm.close()

    # Fit the results to extract the qubit decay time T1
    try:
        from qualang_tools.plot.fitting import Fit

        fit = trace_fit(Fit())
        #plt.figure()
        fit_fig = plt.figure()
        plt.suptitle("T1 measurement")
        plt.subplot(111)
        decay_fit = fit.T1(4 * t_delay, Pe, plot=True)
        qubit_T1 = np.round(np.abs(decay_fit["T1"][0]) / 4) * 4
        plt.xlabel("Delay [ns]")
        plt.ylabel("Pe")
        print(f"Qubit decay time to update in the config: qubit_T1 = {qubit_T1:.0f} ns")
        plt.legend((f"T1 time = {qubit_T1:.0f} ns",))
        plt.title("Qubit 1")

        # plt.subplot(122)
        # decay_fit = fit.T1(4 * t_delay, I2, plot=True)
        # qubit_T1 = np.round(np.abs(decay_fit["T1"][0]) / 4) * 4
        # plt.xlabel("Delay [ns]")
        # plt.ylabel("I quadrature [V]")
        # print(f"Qubit decay time to update in the config: qubit_T1 = {qubit_T1:.0f} ns")
        # plt.legend((f"depletion time = {qubit_T1:.0f} ns",))
        # plt.title("Qubit 2")
        plt.tight_layout()
        plt.show()
    except (Exception,):
        pass
    # Save results
    script_name = Path(__file__).name
    data_handler = DataHandler(root_data_folder=save_dir)
    save_data_dict.update({"I_data": I_res})
    save_data_dict.update({"Q_data": Q_res})
    save_data_dict.update({"Pe_data": Pe})
    save_data_dict.update({"fig_live": fig})
    save_data_dict.update({"fit_plot":fit_fig})
    data_handler.additional_files = {script_name: script_name, **default_additional_files}
    data_handler.save_data(data=save_data_dict, name="_".join(script_name.split("_")[1:]).split(".")[0])

telemetry.end()
