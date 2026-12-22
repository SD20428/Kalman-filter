"""실제 운동 상태에서 자이로스코프와 가속도계 측정값을 만든다 (docs/DESIGN.md 5절)."""

from dataclasses import dataclass

import numpy as np

from config.parameters import GRAVITY, ImuConfig
from simulation.dynamics import GroundTruth, rotation_body_to_world

# 번호를 바꾸면 같은 시드의 결과가 달라진다. 새 스트림은 끝에 추가한다.
_STREAMS = {name: index for index, name in enumerate((
    "gyro_noise", "gyro_bias_walk", "gyro_outlier",
    "accel_noise", "accel_vibration", "accel_outlier"))}


@dataclass(frozen=True)
class ImuData:
    """기체 좌표계(FRD)의 IMU 측정값."""

    time: np.ndarray  # (N,) s
    gyro: np.ndarray  # (N, 3) rad/s
    accel: np.ndarray  # (N, 3) m/s^2, 비력
    gyro_bias: np.ndarray  # (N, 3) rad/s, 실제 바이어스. 평가 전용이며 필터에 전달하지 않는다


def _stream(seed: int, name: str) -> np.random.Generator:
    """노이즈 종류마다 독립된 난수 생성기를 만든다."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(_STREAMS[name],)))


def _white_noise(rng, shape, std, distribution):
    if distribution == "skewed":
        return std * (rng.exponential(size=shape) - 1.0)
    return std * rng.standard_normal(shape)


def _outliers(rng, shape, probability, std):
    occurs = rng.random(shape) < probability
    return occurs * std * rng.standard_normal(shape)


def _gyro_bias(time, config, seed):
    bias = np.array(config.gyro_bias_rad) + np.outer(time, config.gyro_bias_rate_rad)
    increments = _stream(seed, "gyro_bias_walk").standard_normal((time.size - 1, 2))
    increments *= config.gyro_bias_walk_rad * np.sqrt(np.diff(time))[:, None]
    bias[1:, :2] += np.cumsum(increments, axis=0)
    return bias


def _vibration(time, config, seed):
    frequencies = np.array(config.vibration_frequencies_hz)
    phases = _stream(seed, "accel_vibration").uniform(0, 2 * np.pi, (3, frequencies.size))
    arguments = 2 * np.pi * time[:, None, None] * frequencies + phases
    return config.vibration_amplitude * np.sin(arguments).sum(axis=-1)


def specific_force(truth: GroundTruth) -> np.ndarray:
    """이상적인 가속도계 출력 f_b = R_wb^T (a_w - g_w)."""
    gravity = np.array([0.0, 0.0, GRAVITY])
    rotation = rotation_body_to_world(truth.angles)
    return np.einsum("nji,nj->ni", rotation, truth.acceleration - gravity)


def simulate_imu(truth: GroundTruth, config: ImuConfig, seed: int) -> ImuData:
    shape = truth.angular_velocity.shape
    bias = _gyro_bias(truth.time, config, seed)
    gyro = (
        truth.angular_velocity + bias
        + _white_noise(_stream(seed, "gyro_noise"), shape,
                       config.gyro_noise_std_rad, config.noise_shape)
        + _outliers(_stream(seed, "gyro_outlier"), shape,
                    config.gyro_outlier_probability, config.gyro_outlier_std_rad)
    )
    accel = (
        specific_force(truth) + _vibration(truth.time, config, seed)
        + _white_noise(_stream(seed, "accel_noise"), shape,
                       config.accel_noise_std, config.noise_shape)
        + _outliers(_stream(seed, "accel_outlier"), shape,
                    config.accel_outlier_probability, config.accel_outlier_std)
    )
    return ImuData(time=truth.time, gyro=gyro, accel=accel, gyro_bias=bias)
