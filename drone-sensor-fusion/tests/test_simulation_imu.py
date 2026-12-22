"""IMU 시뮬레이터 검증. 통계 검사는 시드를 고정하고 표본 오차보다 넉넉한 허용치를 쓴다."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import skew

from config.parameters import GRAVITY, ImuConfig, MotionConfig, SimulationConfig
from simulation.dynamics import simulate_dynamics
from simulation.imu_simulator import simulate_imu
from simulation.motion_generator import generate_attitude

IDEAL = ImuConfig(gyro_noise_std_deg=0.0, accel_noise_std=0.0)


def make_truth(kind="hover", **simulation):
    config = SimulationConfig(**simulation)
    return simulate_dynamics(generate_attitude(MotionConfig(kind=kind), config), config)


@pytest.fixture(scope="module")
def hover():
    return make_truth()


@pytest.fixture(scope="module")
def long_hover():
    return make_truth(duration=1000.0)


def test_ideal_sensor_at_rest(hover):
    imu = simulate_imu(hover, IDEAL, seed=0)
    np.testing.assert_array_equal(imu.gyro, 0)
    np.testing.assert_allclose(imu.accel, np.tile([0, 0, -GRAVITY], (6001, 1)), atol=1e-12)


@pytest.mark.parametrize("kind", ["sinusoidal", "rapid"])
def test_ideal_sensor_recovers_attitude_and_rates(kind):
    truth = make_truth(kind)
    imu = simulate_imu(truth, IDEAL, seed=0)
    fx, fy, fz = imu.accel.T
    np.testing.assert_array_equal(imu.gyro, truth.angular_velocity)
    np.testing.assert_allclose(np.arctan2(-fy, -fz), truth.angles[:, 0], atol=1e-12)
    np.testing.assert_allclose(np.arctan2(fx, np.hypot(fy, fz)), truth.angles[:, 1], atol=1e-12)


def test_flight_specific_force_is_thrust_plus_drag():
    """비력 = 추력 [0, 0, -T/m] + 항력 R_wb^T (-v/tau). 중력 항 없이 계산한 값과 비교한다."""
    truth = make_truth("rapid", translation_mode="flight")
    roll, pitch = truth.angles[:, 0], truth.angles[:, 1]
    drag_x, drag_y = -truth.velocity[:, :2].T / 0.5
    expected = np.column_stack([
        np.cos(pitch) * drag_x,
        np.sin(roll) * np.sin(pitch) * drag_x + np.cos(roll) * drag_y,
        np.cos(roll) * np.sin(pitch) * drag_x - np.sin(roll) * drag_y
        - GRAVITY / (np.cos(roll) * np.cos(pitch)),
    ])
    np.testing.assert_allclose(simulate_imu(truth, IDEAL, 0).accel, expected, atol=1e-9)


@pytest.mark.parametrize("shape, expected_skew", [("gaussian", 0.0), ("skewed", 2.0)])
def test_white_noise_statistics(long_hover, shape, expected_skew):
    config = ImuConfig(noise_shape=shape)
    imu = simulate_imu(long_hover, config, seed=1)
    for noise, std in ((imu.gyro, config.gyro_noise_std_rad),
                       (imu.accel - [0, 0, -GRAVITY], config.accel_noise_std)):
        np.testing.assert_allclose(noise.mean(axis=0), 0, atol=0.02 * std)
        np.testing.assert_allclose(noise.std(axis=0), std, rtol=0.03)
        np.testing.assert_allclose(skew(noise), expected_skew, atol=0.15)
        lag_one = (noise[1:] * noise[:-1]).mean(axis=0) / std**2
        np.testing.assert_allclose(lag_one, 0, atol=0.02)
        off_diagonal = np.corrcoef(noise.T)[np.triu_indices(3, k=1)]
        np.testing.assert_allclose(off_diagonal, 0, atol=0.02)


def test_constant_and_linear_bias(hover):
    config = replace(IDEAL, gyro_bias_deg=(1.0, -2.0, 0.5), gyro_bias_rate_deg=(0.01, 0.0, -0.02))
    imu = simulate_imu(hover, config, seed=0)
    np.testing.assert_allclose(np.degrees(imu.gyro[0]), [1.0, -2.0, 0.5], atol=1e-12)
    np.testing.assert_allclose(np.degrees(imu.gyro[-1]), [1.6, -2.0, -0.7], atol=1e-12)
    np.testing.assert_array_equal(imu.gyro, imu.gyro_bias)


def test_bias_random_walk_grows_with_sqrt_time(hover):
    config = replace(IDEAL, gyro_bias_walk_deg=0.02)
    bias = np.degrees([simulate_imu(hover, config, seed).gyro_bias for seed in range(500)])
    assert not bias[:, 0].any()
    assert not bias[:, :, 2].any()
    for index, seconds in ((1500, 15.0), (6000, 60.0)):
        np.testing.assert_allclose(
            bias[:, index, :2].std(axis=0), 0.02 * np.sqrt(seconds), rtol=0.1)


def test_vibration_amplitude_and_frequency(hover):
    config = replace(IDEAL, vibration_amplitude=1.5)
    vibration = simulate_imu(hover, config, 0).accel[:6000] - [0, 0, -GRAVITY]
    np.testing.assert_allclose(vibration.std(axis=0), 1.5, rtol=1e-6)  # A * sqrt(2 / 2)
    spectrum = 2 * np.abs(np.fft.rfft(vibration, axis=0)) / 6000
    frequencies = np.fft.rfftfreq(6000, 0.01)
    for axis in range(3):
        np.testing.assert_allclose(frequencies[spectrum[:, axis] > 0.1], [17.0, 31.0])


def test_outlier_rate_and_size(long_hover):
    config = replace(IDEAL, gyro_outlier_probability=0.02, accel_outlier_probability=0.05)
    imu = simulate_imu(long_hover, config, seed=3)
    accel_error = imu.accel - [0, 0, -GRAVITY]
    for values, probability, std in (
            (imu.gyro, 0.02, config.gyro_outlier_std_rad),
            (accel_error, 0.05, config.accel_outlier_std)):
        hits = np.abs(values) > 1e-9
        assert hits.mean() == pytest.approx(probability, rel=0.05)
        assert values[hits].std() == pytest.approx(std, rel=0.05)


def test_seed_controls_reproducibility(hover):
    config = ImuConfig(gyro_bias_walk_deg=0.02, vibration_amplitude=1.0,
                       gyro_outlier_probability=0.01, accel_outlier_probability=0.01)
    first, same, other = (simulate_imu(hover, config, seed) for seed in (7, 7, 8))
    np.testing.assert_array_equal(first.gyro, same.gyro)
    np.testing.assert_array_equal(first.accel, same.accel)
    assert not np.array_equal(first.gyro, other.gyro)
    assert not np.array_equal(first.accel, other.accel)


def test_noise_sources_are_independent(hover):
    """한 노이즈의 설정을 바꿔도 다른 노이즈의 난수열은 바뀌지 않는다."""
    base = simulate_imu(hover, ImuConfig(), seed=5)
    doubled = simulate_imu(hover, ImuConfig(accel_noise_std=0.4), seed=5)
    np.testing.assert_array_equal(base.gyro, doubled.gyro)
    rest = np.array([0, 0, -GRAVITY])
    np.testing.assert_allclose(doubled.accel - rest, 2 * (base.accel - rest), atol=1e-12)

    extra = ImuConfig(gyro_bias_walk_deg=0.1, gyro_outlier_probability=0.1)
    np.testing.assert_array_equal(simulate_imu(hover, extra, seed=5).accel, base.accel)


@pytest.mark.parametrize("arguments", [
    {"noise_shape": "unknown"}, {"accel_outlier_probability": 1.5}, {"gyro_outlier_std_deg": -1.0}])
def test_invalid_sensor_config_is_rejected(arguments):
    with pytest.raises(ValueError):
        ImuConfig(**arguments)
