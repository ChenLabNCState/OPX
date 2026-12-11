"""
Single-qubit gates for qubits driven from a single analog output (configuration_single_input_coupler.py).

Each qubit has two single-input elements on the same port and IF:
    qN_xy       plays the I (Gaussian) part of the DRAG pulse,
    qN_xy_drag  plays the Q (derivative) part,
and the OPX sums them on the port. Playing qN_xy_drag with its frame rotated by +90 deg makes the output
    I(t) cos(wt + phi) - Q(t) sin(wt + phi),
which is exactly what an IQ mixer would produce. y gates are the x waveforms with both frames rotated by another 90 deg.

The two elements must always share the same frame, so use virtual_z / reset_xy_frame / update_xy_frequency
instead of calling frame_rotation_2pi / reset_frame / update_frequency on qN_xy alone.
"""

from qm.qua import align, amp, frame_rotation_2pi, play, reset_frame, update_frequency

XY_ELEMENTS = {
    "q1_xy": ("q1_xy", "q1_xy_drag"),
    "q2_xy": ("q2_xy", "q2_xy_drag"),
}

# gate: (x operation stored in the config, frame phase in units of 2pi)
GATES = {
    "x180": ("x180", 0.0),
    "x90": ("x90", 0.0),
    "-x90": ("-x90", 0.0),
    "y180": ("x180", 0.25),
    "y90": ("x90", 0.25),
    "-y90": ("-x90", 0.25),
}

DRAG_QUADRATURE = 0.25


def xy_elements(qubit):
    """Both drive elements of a qubit, e.g. to include them in align()."""
    return XY_ELEMENTS[qubit]


def play_gate(gate, qubit, amplitude=None):
    """
    Play a DRAG gate on a single-input qubit drive.

    :param gate: one of "x180", "x90", "-x90", "y180", "y90", "-y90".
    :param qubit: "q1" or "q2".
    :param amplitude: optional amplitude prefactor (python number or QUA fixed), applied to both quadratures.
    """
    main, drag = XY_ELEMENTS[qubit]
    operation, phase = GATES[gate]
    pulse = operation if amplitude is None else operation * amp(amplitude)

    align(main, drag)
    if phase:
        frame_rotation_2pi(phase, main)
    frame_rotation_2pi(phase + DRAG_QUADRATURE, drag)
    play(pulse, main)
    play(pulse, drag)
    if phase:
        frame_rotation_2pi(-phase, main)
    frame_rotation_2pi(-(phase + DRAG_QUADRATURE), drag)


def x180(qubit, amplitude=None):
    play_gate("x180", qubit, amplitude)


def x90(qubit, amplitude=None):
    play_gate("x90", qubit, amplitude)


def minus_x90(qubit, amplitude=None):
    play_gate("-x90", qubit, amplitude)


def y180(qubit, amplitude=None):
    play_gate("y180", qubit, amplitude)


def y90(qubit, amplitude=None):
    play_gate("y90", qubit, amplitude)


def minus_y90(qubit, amplitude=None):
    play_gate("-y90", qubit, amplitude)


def virtual_z(qubit, angle_2pi):
    """Virtual Z rotation by angle_2pi (in units of 2pi) on both quadratures."""
    frame_rotation_2pi(angle_2pi, *XY_ELEMENTS[qubit])


def reset_xy_frame(qubit):
    """Reset the frame of both quadratures."""
    reset_frame(*XY_ELEMENTS[qubit])


def update_xy_frequency(qubit, frequency, keep_phase=False):
    """Update the IF of both quadratures so they stay phase locked."""
    for element in XY_ELEMENTS[qubit]:
        update_frequency(element, frequency, keep_phase=keep_phase)
