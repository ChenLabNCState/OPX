"""
        RABI CHEVRON (DURATION VS FREQUENCY)
This sequence involves executing the qubit pulse (such as x180, square_pi, or other types) and measuring the state
of the resonator across various qubit intermediate frequencies and pulse durations.
Analyzing the results allows for determining the qubit and estimating the x180 pulse duration for a specific amplitude.

Prerequisites:
    - Determination of the resonator's resonance frequency when coupled to the qubit of interest (referred to as "resonator_spectroscopy").
    - Calibration of the IQ mixer connected to the qubit drive line (be it an external mixer or an Octave port).
    - Identification of the approximate qubit frequency (referred to as "qubit_spectroscopy").
    - Configuration of the qubit frequency and the desired pi pulse amplitude (labeled as "x180_amp").
    - Set the desired flux bias

Before proceeding to the next node:
    - Adjust the qubit frequency setting, labeled as "qubit_IF", in the configuration.
    - Modify the qubit pulse duration setting, labeled as "x180_len", in the configuration.
"""

from qm.qua import *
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
from qm import SimulationConfig
from configuration_s0 import *
from qualang_tools.results import progress_counter, fetching_tool
from qualang_tools.plot import interrupt_on_close
from qualang_tools.loops import from_array
import matplotlib.pyplot as plt
from qualang_tools.results.data_handler import DataHandler
from scipy.optimize import curve_fit

##################
#   Parameters   #
##################
# Parameters Definition
n_avg = 50  # The number of averages
# The frequency sweep parameters
span = 5 * u.MHz
df = 50 * u.kHz
dfs = np.arange(-span//2, span//2 + 0.1, df)
# Pulse duration sweep (in clock cycles = 4ns) - must be larger than 4 clock cycles
t_min = 4
t_max = 600
dt = 10
durations = np.arange(t_min, t_max, dt)

# Data to save
save_data_dict = {
    "n_avg": n_avg,
    "dfs": dfs,
    "durations": durations,
    "config": config,
}

telemetry = start_qca_telemetry(__file__, params=save_data_dict)

###################
# The QUA program #
###################
with program() as rabi_amp_freq:
    n = declare(int)  # QUA variable for the averaging loop
    f = declare(int)  # QUA variable for the qubit frequency
    t = declare(int)  # QUA variable for the qubit pulse duration
    I = declare(fixed)  # QUA variable for the measured 'I' quadrature
    Q = declare(fixed)  # QUA variable for the measured 'Q' quadrature
    I_st = declare_stream()  # Stream for the 'I' quadrature
    Q_st = declare_stream()  # Stream for the 'Q' quadrature
    n_st = declare_stream()  # Stream for the averaging iteration 'n'

    with for_(n, 0, n < n_avg, n + 1):  # QUA for_ loop for averaging
        with for_(*from_array(t, durations)):  # QUA for_ loop for sweeping the pulse duration
            with for_(*from_array(f, dfs)):  # QUA for_ loop for sweeping the frequency
                # Update the frequency of the digital oscillator linked to the qubit element
                update_frequency("q1_xy", f + qubit_IF_q1)
                # Play the qubit pulse with a variable duration (in clock cycles = 4ns)
                play("x180", "q1_xy", duration=t)
                # Align the two elements to measure after playing the qubit pulse.
                align("q1_xy", "rr1")
                # Measure the state of the resonator.
                # The integration weights have changed to maximize the SNR after having calibrated the IQ blobs.
                measure(
                    "readout",
                    "rr1",
                    None,
                    dual_demod.full("rotated_cos", "rotated_sin", I),
                    dual_demod.full("rotated_minus_sin", "rotated_cos", Q),
                )
                # Wait for the qubit to decay to the ground state
                wait(thermalization_time * u.ns, "rr1")
                # Save the 'I' & 'Q' quadratures to their respective streams
                save(I, I_st)
                save(Q, Q_st)
        # Save the averaging iteration to get the progress bar
        save(n, n_st)

    with stream_processing():
        # Cast the data into a 2D matrix, average the 2D matrices together and store the results on the OPX processor
        I_st.buffer(len(dfs)).buffer(len(durations)).average().save("I")
        Q_st.buffer(len(dfs)).buffer(len(durations)).average().save("Q")
        n_st.save("iteration")


#####################################
#  Open Communication with the QOP  #
#####################################
qmm = trace_qmm(QuantumMachinesManager)(host=qop_ip, port=qop_port, cluster_name=cluster_name)

###########################
# Run or Simulate Program #
###########################
simulate = False

if simulate:
    # Simulates the QUA program for the specified duration
    simulation_config = SimulationConfig(duration=10_000)  # In clock cycles = 4ns
    # Simulate blocks python until the simulation is done
    job = trace_simulate(qmm.simulate)(config, rabi_amp_freq, simulation_config)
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
    job = trace_execute(qm.execute)(rabi_amp_freq)
    # Get results from QUA program
    results = trace_fetching(fetching_tool)(job, data_list=["I", "Q", "iteration"], mode="live")
    # Live plotting
    fig = plt.figure()
    interrupt_on_close(fig, job)  #  Interrupts the job when closing the figure
    while results.is_processing():
        # Fetch results
        I, Q, iteration = results.fetch_all()
        # Convert results into Volts
        S = u.demod2volts(I + 1j * Q, readout_len)
        R = np.abs(S)  # Amplitude
        phase = np.angle(S)  # Phase
        # Progress bar
        progress_counter(iteration, n_avg, start_time=results.get_start_time())
        # Plot results
        plt.subplot(211)
        plt.suptitle(f"Rabi chevron with LO={qubit_1_LO / u.GHz}GHz and IF={qubit_IF_q1 / u.MHz}MHz")
        plt.cla()
        plt.title(r"$R=\sqrt{I^2 + Q^2}$")
        plt.pcolor(dfs / u.MHz, durations * 4, R)
        plt.xlabel("Frequency detuning [MHz]")
        plt.ylabel("Pulse duration [ns]")
        plt.subplot(212)
        plt.cla()
        plt.title("Phase")
        plt.pcolor(dfs / u.MHz, durations * 4, np.unwrap(phase))
        plt.xlabel("Frequency detuning [MHz]")
        plt.ylabel("Pulse duration [ns]")
        plt.tight_layout()
        plt.pause(0.1)
    # Close the quantum machines at the end in order to put all flux biases to 0 so that the fridge doesn't heat-up
    qm.close()


    ###################################################################
    # Extract Rabi oscillation frequency vs detuning & fit chevron    #
    ###################################################################
    # Use rotated I quadrature (in Volts), which has maximum g-e contrast after IQ blob calibration
    S = u.demod2volts(I + 1j * Q, readout_len)
    I_volts = np.real(S)  # shape: (len(durations), len(dfs))
    t_ns = durations * 4.0  # time axis in ns
    dt_ns = dt * 4.0

    # 1. Estimate oscillation frequency for each detuning slice via zero-padded FFT
    n_fft = 16 * len(t_ns)
    fft_freqs_ghz = np.fft.rfftfreq(n_fft, d=dt_ns)  # GHz
    fft_freqs_mhz = fft_freqs_ghz * 1e3              # MHz

    omega_eff_mhz = np.zeros(len(dfs))
    omega_err_mhz = np.zeros(len(dfs))

    def damped_cos(t, amp, freq_ghz, phi, tau, offset):
        return amp * np.exp(-t / tau) * np.cos(2 * np.pi * freq_ghz * t + phi) + offset

    for idx in range(len(dfs)):
        trace = I_volts[:, idx]
        trace_ac = trace - np.mean(trace)

        # FFT initial guess (ignore DC bin 0)
        spectrum = np.abs(np.fft.rfft(trace_ac, n=n_fft))
        spectrum[0] = 0
        f_guess_ghz = fft_freqs_ghz[np.argmax(spectrum)]

        # Refine with time-domain damped cosine fit
        amp_guess = 0.5 * (np.max(trace) - np.min(trace))
        p0 = [amp_guess, f_guess_ghz, np.pi, 2000.0, np.mean(trace)]
        bounds = (
            [0, 0.0, -2 * np.pi, 50.0, -np.inf],
            [np.inf, 0.5, 2 * np.pi, 1e6, np.inf],
        )
        try:
            popt, pcov = curve_fit(damped_cos, t_ns, trace, p0=p0, bounds=bounds, maxfev=5000)
            omega_eff_mhz[idx] = popt[1] * 1e3
            omega_err_mhz[idx] = np.sqrt(np.diag(pcov))[1] * 1e3
        except RuntimeError:
            # Fallback to FFT peak if a far-detuned trace has weak contrast
            omega_eff_mhz[idx] = f_guess_ghz * 1e3
            omega_err_mhz[idx] = np.nan

   # 2. Select center window around the rough minimum and fit a*x^2 + b*x + c
    dfs_mhz = dfs / u.MHz
    valid = np.isfinite(omega_eff_mhz) & (omega_eff_mhz > 0)

    # Half-width (in MHz) around the rough minimum to include in the parabolic fit
    center_half_span_mhz = 1.5
    rough_min_df = dfs_mhz[valid][np.argmin(omega_eff_mhz[valid])]
    center_mask = valid & (np.abs(dfs_mhz - rough_min_df) <= center_half_span_mhz)

    x_fit = dfs_mhz[center_mask]
    y_fit = omega_eff_mhz[center_mask]

    # Fit y = a*x^2 + b*x + c
    coeffs, cov = np.polyfit(x_fit, y_fit, deg=2, cov=True)
    a, b, c = coeffs
    if a <= 0:
        raise ValueError(f"Quadratic fit is not concave-up (a={a:.4f}); adjust center_half_span_mhz.")

    # Vertex (minimum) of a*x^2 + b*x + c: x0 = -b / (2a), y0 = c - b^2 / (4a)
    df_0_fit = -b / (2.0 * a)
    omega_0_fit = c - (b**2) / (4.0 * a)

    # Standard error of vertex position x0 = -b/(2a) via error propagation
    J_x0 = np.array([b / (2.0 * a**2), -1.0 / (2.0 * a), 0.0])
    df_0_err = np.sqrt(J_x0 @ cov @ J_x0)

    optimal_IF = qubit_IF_q1 + df_0_fit * u.MHz
    optimal_x180_ns = 1e3 / (2.0 * omega_0_fit)

    print("==========================================")
    print(f"Quadratic fit: {a:.4f}*df^2 + {b:.4f}*df + {c:.4f}")
    print(f"Minimum detuning df_0  : {df_0_fit:+.4f} ± {df_0_err:.4f} MHz")
    print(f"Optimal qubit_IF_q1    : {optimal_IF / u.MHz:.4f} MHz  (current: {qubit_IF_q1 / u.MHz:.4f} MHz)")
    print(f"On-resonance Rabi freq : {omega_0_fit:.4f} MHz")
    print(f"Estimated x180 length  : {optimal_x180_ns:.1f} ns")
    print("==========================================")

    # 3. Plot chevron and center quadratic fit
    fig_fit, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    pcm = ax1.pcolor(dfs_mhz, t_ns, I_volts, shading="auto")
    ax1.axvline(df_0_fit, color="w", linestyle="--", label=f"Minimum df = {df_0_fit:+.3f} MHz")
    ax1.set_ylabel("Pulse duration [ns]")
    ax1.set_title(f"Rabi Chevron — Optimal IF = {optimal_IF / u.MHz:.4f} MHz")
    ax1.legend(loc="upper right")
    fig_fit.colorbar(pcm, ax=ax1, label="Rotated I [V]")

    ax2.errorbar(dfs_mhz[valid], omega_eff_mhz[valid], yerr=omega_err_mhz[valid], fmt="o", markersize=4, alpha=0.5, label="All extracted freqs")
    ax2.plot(x_fit, y_fit, "ko", markersize=5, label=f"Center fit window (±{center_half_span_mhz} MHz)")

    df_fine = np.linspace(x_fit[0], x_fit[-1], 300)
    ax2.plot(df_fine, a * df_fine**2 + b * df_fine + c, "r-", lw=2,
             label=rf"Quadratic fit ($a={a:.2f}, b={b:.2f}, c={c:.2f}$)")
    ax2.plot(df_0_fit, omega_0_fit, "r*", markersize=12, label=f"Min: {df_0_fit:+.3f} MHz ({omega_0_fit:.3f} MHz)")
    ax2.axvline(df_0_fit, color="k", linestyle="--")
    ax2.set_xlabel("Frequency detuning [MHz]")
    ax2.set_ylabel("Rabi oscillation freq [MHz]")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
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
