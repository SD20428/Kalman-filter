"""자세 궤적에서 기체 각속도와 병진 운동을 계산한다.

세계 좌표계는 NED, 기체 좌표계는 FRD, 오일러각은 ZYX 순서다 (docs/DESIGN.md 2절, 4절).
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from config.parameters import GRAVITY, SimulationConfig
from simulation.motion_generator import AttitudeTrajectory


@dataclass(frozen=True)
class GroundTruth:
    """실제 운동 상태. 배열의 첫 축은 시간이다."""

    time: np.ndarray  # (N,) s
    angles: np.ndarray  # (N, 3) roll, pitch, yaw [rad]
    angular_velocity: np.ndarray  # (N, 3) 기체 좌표계 [rad/s]
    velocity: np.ndarray  # (N, 3) 세계 좌표계 [m/s]
    acceleration: np.ndarray  # (N, 3) 세계 좌표계 [m/s^2]


def rotation_body_to_world(angles: np.ndarray) -> np.ndarray:
    """(N, 3) 오일러각에서 (N, 3, 3) 회전행렬 R_wb 를 만든다. v_w = R_wb v_b."""
    (sr, sp, sy), (cr, cp, cy) = np.sin(angles).T, np.cos(angles).T
    return np.stack([
        np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], axis=-1),
        np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], axis=-1),
        np.stack([-sp, cp * sr, cp * cr], axis=-1),
    ], axis=-2)


def body_rates(angles: np.ndarray, angle_rates: np.ndarray) -> np.ndarray:
    """오일러각 변화율을 기체 각속도 p, q, r 로 변환한다."""
    roll, pitch = angles[:, 0], angles[:, 1]
    roll_rate, pitch_rate, yaw_rate = angle_rates.T
    return np.column_stack([
        roll_rate - yaw_rate * np.sin(pitch),
        pitch_rate * np.cos(roll) + yaw_rate * np.cos(pitch) * np.sin(roll),
        -pitch_rate * np.sin(roll) + yaw_rate * np.cos(pitch) * np.cos(roll),
    ])


def translational_motion(angles: np.ndarray, dt: float,
                         drag_time_constant: float) -> tuple[np.ndarray, np.ndarray]:
    """정지 상태에서 출발하는 고도 유지 비행의 (속도, 가속도).

    dv/dt = g_w + R_wb [0, 0, -T/m] - v/tau 를 푼다. 외력을 샘플 사이에서 선형으로 보면
    한 스텝의 해가 정확하므로 dt 가 tau 보다 커도 발산하지 않는다.
    """
    thrust = GRAVITY / (np.cos(angles[:, 0]) * np.cos(angles[:, 1]))
    force = -thrust[:, None] * rotation_body_to_world(angles)[:, :, 2]
    force[:, 2] = 0.0  # 고도 유지: 추력의 수직 성분이 중력과 상쇄된다

    tau = drag_time_constant
    decay = np.exp(-dt / tau)
    current = tau - tau**2 * (1 - decay) / dt
    previous = tau * (1 - decay) - current
    velocity, _ = lfilter([current, previous], [1.0, -decay], force, axis=0,
                          zi=-current * force[:1])
    return velocity, force - velocity / tau


def simulate_dynamics(trajectory: AttitudeTrajectory, config: SimulationConfig) -> GroundTruth:
    angles = trajectory.angles
    if np.abs(angles[:, 1]).max() > np.radians(config.max_pitch_deg):
        raise ValueError(f"pitch 가 {config.max_pitch_deg} deg 를 넘습니다")

    if config.translation_mode == "flight":
        if np.abs(angles[:, 0]).max() >= np.pi / 2:
            raise ValueError("flight 모드에서는 |roll| < 90 deg 이어야 고도를 유지할 수 있습니다")
        velocity, acceleration = translational_motion(
            angles, config.dt, config.drag_time_constant)
    else:
        velocity, acceleration = np.zeros_like(angles), np.zeros_like(angles)

    return GroundTruth(
        time=trajectory.time,
        angles=angles,
        angular_velocity=body_rates(angles, trajectory.angle_rates),
        velocity=velocity,
        acceleration=acceleration,
    )
