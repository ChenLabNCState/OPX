from pathlib import Path

import numpy as np
import plotly.io as pio
from qualang_tools.config.waveform_tools import drag_gaussian_pulse_waveforms
from qualang_tools.units import unit

pio.renderers.default = "browser"
#######################
# AUXILIARY FUNCTIONS #
#######################
u = unit(coerce_to_integer=True)


# IQ imbalance matrix
def IQ_imbalance(g, phi):
    """
    Creates the correction matrix for the mixer imbalance caused by the gain and phase imbalances, more information can
    be seen here:
    https://docs.qualang.io/libs/examples/mixer-calibration/#non-ideal-mixer
    :param g: relative gain imbalance between the 'I' & 'Q' ports. (unit-less), set to 0 for no gain imbalance.
    :param phi: relative phase imbalance between the 'I' & 'Q' ports (radians), set to 0 for no phase imbalance.
    """
    c = np.cos(phi)
    s = np.sin(phi)
    N = 1 / ((1 - g**2) * (2 * c**2 - 1))
    return [float(N * x) for x in [(1 - g) * c, (1 + g) * s, (1 - g) * s, (1 + g) * c]]


######################
# Network parameters #
######################
qop_ip = "192.168.88.253"  # Write the QM router IP address
cluster_name = 'Cluster_3'  # Write your cluster_name if version >= QOP220
qop_port = None  # Write the QOP port if version < QOP220

#############
# Save Path #
#############
# Path to save data
save_dir = Path(__file__).parent.resolve() / "Data"
save_dir.mkdir(exist_ok=True)

default_additional_files = {
    Path(__file__).name: Path(__file__).name,
    "optimal_weights.npz": "optimal_weights.npz",
}

#####################
# OPX configuration #
#####################
# Set octave_config to None if no octave are present
octave_config = None

#############################################
#              Digital markers              #
#############################################
# Digital output port and timing of the marker sent with every operation of each element.
# delay = 136 ns and buffer = 0 ns align the marker with the analog pulse when the cables have equal length.
# delay + 2 * buffer must be <= 255 ns.
q1_xy_digital_port = 1
q2_xy_digital_port = 2
readout_digital_port = 3
q2_z_digital_port = 4
coupler_z_digital_port = 5

q1_xy_digital_delay = 0
q1_xy_digital_buffer = 0
q2_xy_digital_delay = 0
q2_xy_digital_buffer = 0
readout_digital_delay = 0
readout_digital_buffer = 0
q2_z_digital_delay = 0
q2_z_digital_buffer = 0
coupler_z_digital_delay = 0
coupler_z_digital_buffer = 0

#############################################
#                  Qubits                   #
#############################################
# Qubits are driven directly from a single analog output (no IQ mixer), so the IF is the frequency at the DAC output.
qubit_IF_q1 = 103.6141*u.MHz #was 143 Mhz , LO is set at 3.71 GHz  12/11/2026   
qubit_IF_q2 = 61 * u.MHz

qubit_1_LO = 3.75 *u.GHz #3.71 * u.GHz
qubit_2_LO = 3.623 * u.GHz

# Relaxation time
qubit1_T1 = 3 * u.us
qubit2_T1 = 3 * u.us
coupler_T1 = 3 * u.us
thermalization_time = 500000 #5 * max(qubit1_T1, qubit2_T1, coupler_T1)

# CW pulse parameter
const_len = 1000
const_amp = 125 * u.mV
# Saturation_pulse
saturation_len = 100000
saturation_amp = 0.06  # 0.2

# # Pi pulse parameters,  DRAG pulse, now use same pulse length for pi and pi/2, with corresponding amps
# pi_len = 300 #104  square pulse length     # pulse length must be multiple of 4
# pi2_len = 52     # pulse length must be multiple of 4
# pi_sigma = pi_len / 5
# pi_amp_q1 = 0.2080
# pi2_amp_q1 = 0.1446
# pi_amp_q2 = 0.125

# Square pulse
pi_len = 200 #104  square pulse length     # pulse length must be multiple of 4
pi2_len = 100     # pulse length must be multiple of 4
pi_sigma = pi_len / 5
pi_amp_q1 = 0.1596
pi2_amp_q1 = 0.1024
pi_amp_q2 = 0.125

# DRAG coefficients
drag_coef_q1 = 0
drag_coef_q2 = 0
anharmonicity_q1 = -200 * u.MHz
anharmonicity_q2 = -180 * u.MHz
AC_stark_detuning_q1 = 0 * u.MHz
AC_stark_detuning_q2 = 0 * u.MHz


def drag_iq(amp, drag_coef, anharmonicity, ac_stark_detuning):
    """(I, Q) DRAG waveforms of an x gate. I is played on qN_xy and Q on qN_xy_drag (same port, 90 deg out of phase)."""
    wf_I, wf_Q = drag_gaussian_pulse_waveforms(amp, pi_len, pi_sigma, drag_coef, anharmonicity, ac_stark_detuning)
    return np.array(wf_I), np.array(wf_Q)


# Only x gates are stored; y gates are the same waveforms played with the frame rotated by 90 deg
# (see macros_single_input.py).
x180_I_wf_q1, x180_Q_wf_q1 = drag_iq(pi_amp_q1, drag_coef_q1, anharmonicity_q1, AC_stark_detuning_q1)
x90_I_wf_q1, x90_Q_wf_q1 = drag_iq(pi2_amp_q1, drag_coef_q1, anharmonicity_q1, AC_stark_detuning_q1)
minus_x90_I_wf_q1, minus_x90_Q_wf_q1 = drag_iq(-pi2_amp_q1, drag_coef_q1, anharmonicity_q1, AC_stark_detuning_q1)

x180_I_wf_q2, x180_Q_wf_q2 = drag_iq(pi_amp_q2, drag_coef_q2, anharmonicity_q2, AC_stark_detuning_q2)
x90_I_wf_q2, x90_Q_wf_q2 = drag_iq(pi_amp_q2 / 2, drag_coef_q2, anharmonicity_q2, AC_stark_detuning_q2)
minus_x90_I_wf_q2, minus_x90_Q_wf_q2 = drag_iq(-pi_amp_q2 / 2, drag_coef_q2, anharmonicity_q2, AC_stark_detuning_q2)

##########################################
#               Flux lines               #
##########################################
flux_settle_time = 1000 * u.ns

max_frequency_point2 = 0.0
coupler_idle_point = 0.0

# Resonator frequency versus flux fit parameters according to resonator_spec_vs_flux
# amplitude * np.cos(2 * np.pi * frequency * x + phase) + offset
amplitude_fit2, frequency_fit2, phase_fit2, offset_fit2 = [-1.74355698e+05,  1.00895868e+02, -2.95203207e+00,  1.40794377e+08]
amplitude_fit_c, frequency_fit_c, phase_fit_c, offset_fit_c = [0, 0, 0, 0]

const_flux_len = 200
const_flux_amp = 0.45

#############################################
#                Resonators                 #
#############################################
# rr1, rr2 and rr3 share the same readout line (same I/Q outputs, LO, mixer and ADC inputs).
# The sum of the readout amplitudes played simultaneously must remain below 0.5 V.
resonator_LO = 6.5 * u.GHz
# Resonators IF
resonator_IF_q1 =66.73*u.MHz #66.73 * u.MHz #6.56
resonator_IF_q2 = 141.177132 * u.MHz #6.64
resonator_IF_c = 209.809984 * u.MHz #6.71

# Mixer parameters
mixer_resonator_g_q1 = 0.0
mixer_resonator_g_q2 = 0.0
mixer_resonator_g_c = 0.0
mixer_resonator_phi_q1 = -0.00
mixer_resonator_phi_q2 = -0.00
mixer_resonator_phi_c = -0.00

# Readout pulse parameters
readout_len = 10000
readout_amp_q1 = 0.1 # 0.25 #0.02
readout_amp_q2 = 0.01
readout_amp_c = 0.125

# TOF and depletion time
time_of_flight = 28 + 180  # must be a multiple of 4
depletion_time = 2 * u.us

opt_weights = False
if opt_weights:
    weights_q1 = np.load("optimal_weights_q1.npz")
    opt_weights_real_q1 = [(x, weights_q1["division_length"] * 4) for x in weights_q1["weights_real"]]
    opt_weights_minus_imag_q1 = [(x, weights_q1["division_length"] * 4) for x in weights_q1["weights_minus_imag"]]
    opt_weights_imag_q1 = [(x, weights_q1["division_length"] * 4) for x in weights_q1["weights_imag"]]
    opt_weights_minus_real_q1 = [(x, weights_q1["division_length"] * 4) for x in weights_q1["weights_minus_real"]]

    weights_q2 = np.load("optimal_weights_q2.npz")
    opt_weights_real_q2 = [(x, weights_q2["division_length"] * 4) for x in weights_q2["weights_real"]]
    opt_weights_minus_imag_q2 = [(x, weights_q2["division_length"] * 4) for x in weights_q2["weights_minus_imag"]]
    opt_weights_imag_q2 = [(x, weights_q2["division_length"] * 4) for x in weights_q2["weights_imag"]]
    opt_weights_minus_real_q2 = [(x, weights_q2["division_length"] * 4) for x in weights_q2["weights_minus_real"]]

    weights_c = np.load("optimal_weights_c.npz")
    opt_weights_real_c = [(x, weights_c["division_length"] * 4) for x in weights_c["weights_real"]]
    opt_weights_minus_imag_c = [(x, weights_c["division_length"] * 4) for x in weights_c["weights_minus_imag"]]
    opt_weights_imag_c = [(x, weights_c["division_length"] * 4) for x in weights_c["weights_imag"]]
    opt_weights_minus_real_c = [(x, weights_c["division_length"] * 4) for x in weights_c["weights_minus_real"]]

else:
    opt_weights_real_q1 = [(1.0, readout_len)]
    opt_weights_minus_imag_q1 = [(0.0, readout_len)]
    opt_weights_imag_q1 = [(0.0, readout_len)]
    opt_weights_minus_real_q1 = [(-1.0, readout_len)]
    opt_weights_real_q2 = [(1.0, readout_len)]
    opt_weights_minus_imag_q2 = [(0.0, readout_len)]
    opt_weights_imag_q2 = [(0.0, readout_len)]
    opt_weights_minus_real_q2 = [(-1.0, readout_len)]
    opt_weights_real_c = [(1.0, readout_len)]
    opt_weights_minus_imag_c = [(0.0, readout_len)]
    opt_weights_imag_c = [(0.0, readout_len)]
    opt_weights_minus_real_c = [(-1.0, readout_len)]

# state discrimination
rotation_angle_q1 =(-84.1/ 180) * np.pi #2*(140 / 180) * np.pi #(144.4 / 180) * np.pi  # 275
rotation_angle_q2 = (0.0 / 180) * np.pi
rotation_angle_c = (0.0 / 180) * np.pi
ge_threshold_q1 = -2.276e-03 #7.035e-04
ge_threshold_q2 = 0.0
ge_threshold_c = 0.0

# Dissipation engineer 

wait_decay = 10000   # ns

#############################################
#                  Config                   #
#############################################
config = {
    "version": 1,
    "controllers": {
        "con1": {
            "analog_outputs": {
                1: {"offset": 0.0},  # qubit1 XY
                3: {"offset": 0.0},  # qubit2 XY
                5: {"offset": 0.0},  # I readout line
                6: {"offset": 0.0},  # Q readout line
                7: {"offset": max_frequency_point2},  # qubit2 Z
                8: {"offset": coupler_idle_point},  # coupler Z
            },
            "digital_outputs": {
                q1_xy_digital_port: {},
                q2_xy_digital_port: {},
                readout_digital_port: {},
                q2_z_digital_port: {},
                coupler_z_digital_port: {},
            },
            "analog_inputs": {
                1: {"offset": -0.423869, "gain_db": 20},  # I from down-conversion
                2: {"offset": 0.166065, "gain_db": 20},  # Q from down-conversion
            },
        },
    },
    "elements": {
        "rr1": {
            "mixInputs": {
                "I": ("con1", 5),
                "Q": ("con1", 6),
                "lo_frequency": resonator_LO,
                "mixer": "mixer_resonator",
            },
            "intermediate_frequency": resonator_IF_q1,
            "digitalInputs": {
                "switch": {
                    "port": ("con1", readout_digital_port),
                    "delay": readout_digital_delay,
                    "buffer": readout_digital_buffer,
                },
            },
            "operations": {
                "cw": "const_pulse",
                "readout": "readout_pulse_q1",
            },
            "outputs": {
                "out1": ("con1", 1),
                "out2": ("con1", 2),
            },
            "time_of_flight": time_of_flight,
            "smearing": 0,
        },
        "rr2": {
            "mixInputs": {
                "I": ("con1", 5),
                "Q": ("con1", 6),
                "lo_frequency": resonator_LO,
                "mixer": "mixer_resonator",
            },
            "intermediate_frequency": resonator_IF_q2,  # frequency at offset ch7
            "digitalInputs": {
                "switch": {
                    "port": ("con1", readout_digital_port),
                    "delay": readout_digital_delay,
                    "buffer": readout_digital_buffer,
                },
            },
            "operations": {
                "cw": "const_pulse",
                "readout": "readout_pulse_q2",
            },
            "outputs": {
                "out1": ("con1", 1),
                "out2": ("con1", 2),
            },
            "time_of_flight": time_of_flight,
            "smearing": 0,
        },
        "rr3": {
            "mixInputs": {
                "I": ("con1", 5),
                "Q": ("con1", 6),
                "lo_frequency": resonator_LO,
                "mixer": "mixer_resonator",
            },
            "intermediate_frequency": resonator_IF_c,  # frequency at offset ch8
            "digitalInputs": {
                "switch": {
                    "port": ("con1", readout_digital_port),
                    "delay": readout_digital_delay,
                    "buffer": readout_digital_buffer,
                },
            },
            "operations": {
                "cw": "const_pulse",
                "readout": "readout_pulse_c",
            },
            "outputs": {
                "out1": ("con1", 1),
                "out2": ("con1", 2),
            },
            "time_of_flight": time_of_flight,
            "smearing": 0,
        },
        "q1_xy": {
            "singleInput": {
                "port": ("con1", 1),
            },
            "intermediate_frequency": qubit_IF_q1,
            "digitalInputs": {
                "switch": {
                    "port": ("con1", q1_xy_digital_port),
                    "delay": q1_xy_digital_delay,
                    "buffer": q1_xy_digital_buffer,
                },
            },
            "operations": {
                "cw": "const_single_pulse",
                "saturation": "saturation_pulse",
                "x180": "x180_pulse_q1",
                "x90": "x90_pulse_q1",
                "-x90": "-x90_pulse_q1",
                "x180_sq": "x180_square_pulse_q1",
                "x90_sq": "x90_square_pulse_q1",
                "minus_x90_sq": "minus_x90_square_pulse_q1",

            },
        },
        # DRAG quadrature of qubit1: same port and IF as q1_xy, played simultaneously with a +90 deg frame offset.
        "q1_xy_drag": {
            "singleInput": {
                "port": ("con1", 1),
            },
            "intermediate_frequency": qubit_IF_q1,
            "operations": {
                "x180": "x180_drag_pulse_q1",
                "x90": "x90_drag_pulse_q1",
                "-x90": "-x90_drag_pulse_q1",
            },
        },
        "q2_xy": {
            "singleInput": {
                "port": ("con1", 3),
            },
            "intermediate_frequency": qubit_IF_q2,  # frequency at offset ch7 (max freq)
            "digitalInputs": {
                "switch": {
                    "port": ("con1", q2_xy_digital_port),
                    "delay": q2_xy_digital_delay,
                    "buffer": q2_xy_digital_buffer,
                },
            },
            "operations": {
                "cw": "const_single_pulse",
                "saturation": "saturation_pulse",
                "x180": "x180_pulse_q2",
                "x90": "x90_pulse_q2",
                "-x90": "-x90_pulse_q2",
            },
        },
        # DRAG quadrature of qubit2: same port and IF as q2_xy, played simultaneously with a +90 deg frame offset.
        "q2_xy_drag": {
            "singleInput": {
                "port": ("con1", 3),
            },
            "intermediate_frequency": qubit_IF_q2,
            "operations": {
                "x180": "x180_drag_pulse_q2",
                "x90": "x90_drag_pulse_q2",
                "-x90": "-x90_drag_pulse_q2",
            },
        },
        "q2_z": {
            "singleInput": {
                "port": ("con1", 7),
            },
            "digitalInputs": {
                "switch": {
                    "port": ("con1", q2_z_digital_port),
                    "delay": q2_z_digital_delay,
                    "buffer": q2_z_digital_buffer,
                },
            },
            "operations": {
                "const": "const_flux_pulse",
            },
        },
        "coupler_z": {
            "singleInput": {
                "port": ("con1", 8),
            },
            "digitalInputs": {
                "switch": {
                    "port": ("con1", coupler_z_digital_port),
                    "delay": coupler_z_digital_delay,
                    "buffer": coupler_z_digital_buffer,
                },
            },
            "operations": {
                "const": "const_flux_pulse",
            },
        },
    },
    "pulses": {
        "const_flux_pulse": {
            "operation": "control",
            "length": const_flux_len,
            "waveforms": {
                "single": "const_flux_wf",
            },
            "digital_marker": "ON",
        },
        "const_pulse": {
            "operation": "control",
            "length": const_len,
            "waveforms": {
                "I": "const_wf",
                "Q": "zero_wf",
            },
            "digital_marker": "ON",
        },
        "const_single_pulse": {
            "operation": "control",
            "length": const_len,
            "waveforms": {
                "single": "const_wf",
            },
            "digital_marker": "ON",
        },
        "saturation_pulse": {
            "operation": "control",
            "length": saturation_len,
            "waveforms": {
                "single": "saturation_wf",
            },
            "digital_marker": "ON",
        },
        "x180_square_pulse_q1":{
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x180_square_pulse_q1_wf",
                #"Q": "zero_wf",
            },
            "digital_marker": "ON",

        },

        "x90_square_pulse_q1":{
            "operation": "control",
            "length": pi2_len,
            "waveforms": {
                "single": "x90_square_pulse_q1_wf",
                #"Q": "zero_wf",
            },
        
        },


        

        
        "x90_pulse_q1": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x90_I_wf_q1",
            },
            "digital_marker": "ON",
        },
        "x180_pulse_q1": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x180_I_wf_q1",
            },
            "digital_marker": "ON",
        },
        "-x90_pulse_q1": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "minus_x90_I_wf_q1",
            },
            "digital_marker": "ON",
        },
        "x90_drag_pulse_q1": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x90_Q_wf_q1",
            },
        },
        "x180_drag_pulse_q1": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x180_Q_wf_q1",
            },
        },
        "-x90_drag_pulse_q1": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "minus_x90_Q_wf_q1",
            },
        },
        "x90_pulse_q2": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x90_I_wf_q2",
            },
            "digital_marker": "ON",
        },
        "x180_pulse_q2": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x180_I_wf_q2",
            },
            "digital_marker": "ON",
        },
        "-x90_pulse_q2": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "minus_x90_I_wf_q2",
            },
            "digital_marker": "ON",
        },
        "x90_drag_pulse_q2": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x90_Q_wf_q2",
            },
        },
        "x180_drag_pulse_q2": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "x180_Q_wf_q2",
            },
        },
        "-x90_drag_pulse_q2": {
            "operation": "control",
            "length": pi_len,
            "waveforms": {
                "single": "minus_x90_Q_wf_q2",
            },
        },
        "readout_pulse_q1": {
            "operation": "measurement",
            "length": readout_len,
            "waveforms": {
                "I": "readout_wf_q1",
                "Q": "zero_wf",
            },
            "integration_weights": {
                "cos": "cosine_weights",
                "sin": "sine_weights",
                "minus_sin": "minus_sine_weights",
                "rotated_cos": "rotated_cosine_weights_q1",
                "rotated_sin": "rotated_sine_weights_q1",
                "rotated_minus_sin": "rotated_minus_sine_weights_q1",
                "opt_cos": "opt_cosine_weights_q1",
                "opt_sin": "opt_sine_weights_q1",
                "opt_minus_sin": "opt_minus_sine_weights_q1",
            },
            "digital_marker": "ON",
        },
        "readout_pulse_q2": {
            "operation": "measurement",
            "length": readout_len,
            "waveforms": {
                "I": "readout_wf_q2",
                "Q": "zero_wf",
            },
            "integration_weights": {
                "cos": "cosine_weights",
                "sin": "sine_weights",
                "minus_sin": "minus_sine_weights",
                "rotated_cos": "rotated_cosine_weights_q2",
                "rotated_sin": "rotated_sine_weights_q2",
                "rotated_minus_sin": "rotated_minus_sine_weights_q2",
                "opt_cos": "opt_cosine_weights_q2",
                "opt_sin": "opt_sine_weights_q2",
                "opt_minus_sin": "opt_minus_sine_weights_q2",
            },
            "digital_marker": "ON",
        },
        "readout_pulse_c": {
            "operation": "measurement",
            "length": readout_len,
            "waveforms": {
                "I": "readout_wf_c",
                "Q": "zero_wf",
            },
            "integration_weights": {
                "cos": "cosine_weights",
                "sin": "sine_weights",
                "minus_sin": "minus_sine_weights",
                "rotated_cos": "rotated_cosine_weights_c",
                "rotated_sin": "rotated_sine_weights_c",
                "rotated_minus_sin": "rotated_minus_sine_weights_c",
                "opt_cos": "opt_cosine_weights_c",
                "opt_sin": "opt_sine_weights_c",
                "opt_minus_sin": "opt_minus_sine_weights_c",
            },
            "digital_marker": "ON",
        },

        "minus_x90_square_pulse_q1":{
            "operation": "control",
            "length": pi2_len,
            "waveforms": {
                "single": "minus_x90_square_pulse_q1_wf",
                #"Q": "zero_wf",
            },
            "digital_marker": "ON",
        }
    },
    "waveforms": {
        "const_wf": {"type": "constant", "sample": const_amp},
        "saturation_wf": {"type": "constant", "sample": saturation_amp},
        "const_flux_wf": {"type": "constant", "sample": const_flux_amp},
        "zero_wf": {"type": "constant", "sample": 0.0},
        "x180_square_pulse_q1_wf":{"type": "constant", "sample": pi_amp_q1},
        "x90_square_pulse_q1_wf":{"type": "constant", "sample": pi_amp_q1},
        "minus_x90_square_pulse_q1_wf":{"type": "constant", "sample": -1*pi_amp_q1},
        "x90_I_wf_q1": {"type": "arbitrary", "samples": x90_I_wf_q1.tolist()},
        "x90_Q_wf_q1": {"type": "arbitrary", "samples": x90_Q_wf_q1.tolist()},
        "x180_I_wf_q1": {"type": "arbitrary", "samples": x180_I_wf_q1.tolist()},
        "x180_Q_wf_q1": {"type": "arbitrary", "samples": x180_Q_wf_q1.tolist()},
        "minus_x90_I_wf_q1": {"type": "arbitrary", "samples": minus_x90_I_wf_q1.tolist()},
        "minus_x90_Q_wf_q1": {"type": "arbitrary", "samples": minus_x90_Q_wf_q1.tolist()},
        "x90_I_wf_q2": {"type": "arbitrary", "samples": x90_I_wf_q2.tolist()},
        "x90_Q_wf_q2": {"type": "arbitrary", "samples": x90_Q_wf_q2.tolist()},
        "x180_I_wf_q2": {"type": "arbitrary", "samples": x180_I_wf_q2.tolist()},
        "x180_Q_wf_q2": {"type": "arbitrary", "samples": x180_Q_wf_q2.tolist()},
        "minus_x90_I_wf_q2": {"type": "arbitrary", "samples": minus_x90_I_wf_q2.tolist()},
        "minus_x90_Q_wf_q2": {"type": "arbitrary", "samples": minus_x90_Q_wf_q2.tolist()},
        "readout_wf_q1": {"type": "constant", "sample": readout_amp_q1},
        "readout_wf_q2": {"type": "constant", "sample": readout_amp_q2},
        "readout_wf_c": {"type": "constant", "sample": readout_amp_c},
    },
    "digital_waveforms": {
        "ON": {"samples": [(1, 0)]},
    },
    "integration_weights": {
        "cosine_weights": {
            "cosine": [(1.0, readout_len)],
            "sine": [(0.0, readout_len)],
        },
        "sine_weights": {
            "cosine": [(0.0, readout_len)],
            "sine": [(1.0, readout_len)],
        },
        "minus_sine_weights": {
            "cosine": [(0.0, readout_len)],
            "sine": [(-1.0, readout_len)],
        },
        "rotated_cosine_weights_q1": {
            "cosine": [(np.cos(rotation_angle_q1), readout_len)],
            "sine": [(np.sin(rotation_angle_q1), readout_len)],
        },
        "rotated_sine_weights_q1": {
            "cosine": [(-np.sin(rotation_angle_q1), readout_len)],
            "sine": [(np.cos(rotation_angle_q1), readout_len)],
        },
        "rotated_minus_sine_weights_q1": {
            "cosine": [(np.sin(rotation_angle_q1), readout_len)],
            "sine": [(-np.cos(rotation_angle_q1), readout_len)],
        },
        "rotated_cosine_weights_q2": {
            "cosine": [(np.cos(rotation_angle_q2), readout_len)],
            "sine": [(np.sin(rotation_angle_q2), readout_len)],
        },
        "rotated_sine_weights_q2": {
            "cosine": [(-np.sin(rotation_angle_q2), readout_len)],
            "sine": [(np.cos(rotation_angle_q2), readout_len)],
        },
        "rotated_minus_sine_weights_q2": {
            "cosine": [(np.sin(rotation_angle_q2), readout_len)],
            "sine": [(-np.cos(rotation_angle_q2), readout_len)],
        },
        "rotated_cosine_weights_c": {
            "cosine": [(np.cos(rotation_angle_c), readout_len)],
            "sine": [(np.sin(rotation_angle_c), readout_len)],
        },
        "rotated_sine_weights_c": {
            "cosine": [(-np.sin(rotation_angle_c), readout_len)],
            "sine": [(np.cos(rotation_angle_c), readout_len)],
        },
        "rotated_minus_sine_weights_c": {
            "cosine": [(np.sin(rotation_angle_c), readout_len)],
            "sine": [(-np.cos(rotation_angle_c), readout_len)],
        },
        "opt_cosine_weights_q1": {
            "cosine": opt_weights_real_q1,
            "sine": opt_weights_minus_imag_q1,
        },
        "opt_sine_weights_q1": {
            "cosine": opt_weights_imag_q1,
            "sine": opt_weights_real_q1,
        },
        "opt_minus_sine_weights_q1": {
            "cosine": opt_weights_minus_imag_q1,
            "sine": opt_weights_minus_real_q1,
        },
        "opt_cosine_weights_q2": {
            "cosine": opt_weights_real_q2,
            "sine": opt_weights_minus_imag_q2,
        },
        "opt_sine_weights_q2": {
            "cosine": opt_weights_imag_q2,
            "sine": opt_weights_real_q2,
        },
        "opt_minus_sine_weights_q2": {
            "cosine": opt_weights_minus_imag_q2,
            "sine": opt_weights_minus_real_q2,
        },
        "opt_cosine_weights_c": {
            "cosine": opt_weights_real_c,
            "sine": opt_weights_minus_imag_c,
        },
        "opt_sine_weights_c": {
            "cosine": opt_weights_imag_c,
            "sine": opt_weights_real_c,
        },
        "opt_minus_sine_weights_c": {
            "cosine": opt_weights_minus_imag_c,
            "sine": opt_weights_minus_real_c,
        },
    },
    "mixers": {
        "mixer_resonator": [
            {
                "intermediate_frequency": resonator_IF_q1,
                "lo_frequency": resonator_LO,
                "correction": IQ_imbalance(mixer_resonator_g_q1, mixer_resonator_phi_q1),
            },
            {
                "intermediate_frequency": resonator_IF_q2,
                "lo_frequency": resonator_LO,
                "correction": IQ_imbalance(mixer_resonator_g_q2, mixer_resonator_phi_q2),
            },
            {
                "intermediate_frequency": resonator_IF_c,
                "lo_frequency": resonator_LO,
                "correction": IQ_imbalance(mixer_resonator_g_c, mixer_resonator_phi_c),
            },
        ],
    },
}
