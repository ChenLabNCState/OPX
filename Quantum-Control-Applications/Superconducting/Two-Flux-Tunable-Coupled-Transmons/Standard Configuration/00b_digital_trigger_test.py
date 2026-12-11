"""
        DIGITAL TRIGGER TEST
Sends a TTL trigger on OPX+ digital output 5, then plays a pulse on q1_xy.

A "trigger_d5" element with no analog outputs is added to a copy of the configuration.
Playing its "trigger" operation drives digital output 5 high for `trigger_len` ns.
The sequence repeats every `repetition_period` ns so it can be viewed on a scope:
    - Scope CH1: OPX+ digital output 5 (trigger, set the scope to trigger on it)
    - Scope CH2: OPX+ analog output 1 (q1_xy)

Note: q1_xy pulses carry digital_marker "ON", so digital output 1 also goes high during the q1_xy pulse.
Note: digital output 5 is also routed to "coupler_z" in configuration.py. Any coupler_z pulse with a
digital marker will also drive this port.
"""

import copy

from qm.qua import *
from qm import QuantumMachinesManager, SimulationConfig
from configuration import *

###################
#   Parameters    #
###################
trigger_port = 5  # OPX+ digital output used for the trigger
trigger_len = 100  # Trigger high time in ns (multiple of 4, >= 16)
trigger_to_pulse_delay = 200  # Time between trigger rising edge and q1_xy pulse start in ns (multiple of 4, >= 16, or 0)
qubit_operation = "x180"  # Operation played on q1_xy ("cw", "x180", "x90", "saturation", ...)
repetition_period = 10_000  # Time between repetitions in ns (multiple of 4)
simulate = False


###########################
# Add the trigger element #
###########################
trig_config = copy.deepcopy(config)
trig_config["controllers"]["con1"]["digital_outputs"].setdefault(trigger_port, {})
trig_config["elements"]["trigger_d5"] = {
    "digitalInputs": {
        "trig": {"port": ("con1", trigger_port), "delay": 0, "buffer": 0},
    },
    "operations": {"trigger": "trigger_pulse"},
}
trig_config["pulses"]["trigger_pulse"] = {
    "operation": "control",
    "length": trigger_len,
    "digital_marker": "ON",
}

###################
# The QUA program #
###################
with program() as digital_trigger_test:
    with infinite_loop_():
        # Fire the trigger and start the q1_xy pulse trigger_to_pulse_delay later
        play("trigger", "trigger_d5")
        if trigger_to_pulse_delay > 0:
            wait(trigger_to_pulse_delay // 4, "q1_xy")
        play(qubit_operation, "q1_xy")
        # Wait before the next repetition
        align("trigger_d5", "q1_xy")
        wait(repetition_period // 4, "trigger_d5", "q1_xy")

#####################################
#  Open Communication with the QOP  #
#####################################
qmm = QuantumMachinesManager(host=qop_ip, port=qop_port, cluster_name=cluster_name)

###########################
# Run or Simulate Program #
###########################
if simulate:
    simulation_config = SimulationConfig(duration=5_000)  # In clock cycles = 4ns
    job = qmm.simulate(trig_config, digital_trigger_test, simulation_config)
    samples = job.get_simulated_samples()
    samples.con1.plot(analog_ports=["1"], digital_ports=[str(trigger_port), "1"])
    import matplotlib.pyplot as plt

    plt.show()
else:
    qm = qmm.open_qm(trig_config)
    job = qm.execute(digital_trigger_test)
    print(f"Running: trigger on digital output {trigger_port} -> '{qubit_operation}' on q1_xy. Press Enter to stop.")
    input()
    job.halt()
    qm.close()
