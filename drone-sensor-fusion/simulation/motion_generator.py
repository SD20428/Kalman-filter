"""미분 가능한 해석 함수로 실제 자세 궤적을 만든다.

각도와 각도 변화율을 함께 해석적으로 계산하므로 Ground Truth 에 수치 미분·적분 오차가 없다.
"""

from dataclasses import dataclass

import numpy as np

from config.parameters import MotionConfig, SimulationConfig


@dataclass(frozen=True)
class AttitudeTrajectory:
    """time: (N,) s, angles: (N, 3) rad, angle_rates: (N, 3) rad/s. 열 순서는 roll, pitch, yaw."""

    time: np.ndarray
    angles: np.ndarray
    angle_rates: np.ndarray


def _sum_of_sines(time, components):
    angle, rate = np.zeros_like(time), np.zeros_like(time)
    for amplitude_deg, frequency_hz, phase_deg in components:
        amplitude, omega = np.radians(amplitude_deg), 2 * np.pi * frequency_hz
        argument = omega * time + np.radians(phase_deg)
        angle += amplitude * np.sin(argument)
        rate += amplitude * omega * np.cos(argument)
    return angle, rate


def _rapid_sequence(time, targets_deg, interval, transition):
    """목표 각도 사이를 5차 다항식으로 잇는다. 구간 경계에서 각속도와 각가속도가 0 이다."""
    targets = np.radians(targets_deg)
    segment = np.floor(time / interval).astype(int)
    s = np.clip((time - segment * interval) / transition, 0.0, 1.0)
    end = targets[segment % targets.size]
    start = np.where(segment == 0, end, targets[(segment - 1) % targets.size])
    delta = end - start
    angle = start + delta * s**3 * (10 - 15 * s + 6 * s**2)
    rate = delta * 30 * s**2 * (1 - s) ** 2 / transition
    return angle, rate


def generate_attitude(motion: MotionConfig, simulation: SimulationConfig) -> AttitudeTrajectory:
    time = np.arange(simulation.n_samples) * simulation.dt
    if motion.kind == "sinusoidal":
        roll, roll_rate = _sum_of_sines(time, motion.roll_sines)
        pitch, pitch_rate = _sum_of_sines(time, motion.pitch_sines)
    elif motion.kind == "rapid":
        timing = motion.rapid_interval_s, motion.rapid_transition_s
        roll, roll_rate = _rapid_sequence(time, motion.rapid_roll_deg, *timing)
        pitch, pitch_rate = _rapid_sequence(time, motion.rapid_pitch_deg, *timing)
    else:  # hover
        roll = roll_rate = pitch = pitch_rate = np.zeros_like(time)

    yaw_rate = np.full_like(time, np.radians(motion.yaw_rate_deg))
    return AttitudeTrajectory(
        time=time,
        angles=np.column_stack([roll, pitch, yaw_rate * time]),
        angle_rates=np.column_stack([roll_rate, pitch_rate, yaw_rate]),
    )
