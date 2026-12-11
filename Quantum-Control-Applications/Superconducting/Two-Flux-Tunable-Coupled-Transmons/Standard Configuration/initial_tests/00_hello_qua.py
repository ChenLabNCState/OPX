"""
A simple sandbox to showcase different QUA functionalities during the installation.
"""

from qm.qua import *
from qm import QuantumMachinesManager
from qua_libs_core.telemetry import (
    start_qca_telemetry,
    trace_execute,
    trace_get_simulated_samples,
    trace_open_qm,
    trace_qmm,
    trace_simulate,
)
from qm import SimulationConfig
from configuration import *


###################
# The QUA program #
###################
with program() as hello_qua:
    with infinite_loop_():
        wait(1000//4, "q1_xy")
        play("cw", "q1_xy")


    # with infinite_loop_():
    #     play("cw", "q1_xy")
    # set_dc_offset("q2_z", "single", 0.153)
    # play("cw", "q1_xy")


#####################################
#  Open Communication with the QOP  #
#####################################
telemetry = start_qca_telemetry(__file__)

qmm = trace_qmm(QuantumMachinesManager)(host=qop_ip, port=qop_port, cluster_name=cluster_name)

###########################
# Run or Simulate Program #
###########################

simulate = False

if simulate:
    # Simulates the QUA program for the specified duration
    simulation_config = SimulationConfig(duration=10_000)  # In clock cycles = 4ns
    # Simulate blocks python until the simulation is done
    job = trace_simulate(qmm.simulate)(config, hello_qua, simulation_config)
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
    # Open a quantum machine to execute the QUA program
    qm = trace_open_qm(qmm.open_qm)(config)
    # Send the QUA program to the OPX, which compiles and executes it - Execute does not block python!
    job = trace_execute(qm.execute)(hello_qua)

telemetry.end()
