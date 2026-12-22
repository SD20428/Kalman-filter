"""상보 필터와 공통 실행 루프 검증."""

from dataclasses import replace

import numpy as np
import pytest

from config.parameters import GRAVITY, FilterConfig, ImuConfig, MotionConfig, SimulationConfig
from evaluation.metrics import attitude_error_deg, mae, max_absolute_error, rmse
from filters.common import accel_to_angles, run_filter, wrap_angle
from filters.complementary import ComplementaryFilter
from simulation.dynamics import simulate_dynamics
from simulation.imu_simulator import simulate_imu
from simulation.motion_generator import generate_attitude

IDEAL = ImuConfig(gyro_noise_std_deg=0.0, accel_noise_std=0.0)


def make_filter(alpha=0.98, coupled=False):
    return ComplementaryFilter(replace(FilterConfig(), complementary_alpha=alpha), coupled)


def run(kind="hover", imu_config=IDEAL, alpha=0.98, coupled=False, seed=0, **simulation):
    config = SimulationConfig(**simulation)
    truth = simulate_dynamics(generate_attitude(MotionConfig(kind=kind), config), config)
    imu = simulate_imu(truth, imu_config, seed)
    estimate = run_filter(make_filter(alpha, coupled), imu.time, imu.gyro, imu.accel)
    return estimate, attitude_error_deg(estimate.angles, truth.angles[:, :2])


def accel_at(roll, pitch):
    return GRAVITY * np.array([np.sin(pitch), -np.sin(roll) * np.cos(pitch),
                               -np.cos(roll) * np.cos(pitch)])


def test_metrics():
    error = np.array([[3.0, -1.0], [-4.0, 1.0]])
    np.testing.assert_allclose(rmse(error), [np.sqrt(12.5), 1.0])
    np.testing.assert_allclose(mae(error), [3.5, 1.0])
    np.testing.assert_allclose(max_absolute_error(error), [4.0, 1.0])
    np.testing.assert_allclose(
        attitude_error_deg(np.radians([179.0]), np.radians([-179.0])), [-2.0])


def test_single_step_matches_hand_calculation():
    """0.9 * (0.1 + 0.2 * 0.5) + 0.1 * 0.3 = 0.21"""
    attitude_filter = make_filter(alpha=0.9)
    attitude_filter.initialize(accel_at(0.1, 0.0))
    attitude_filter.step(np.array([0.2, 0.0, 0.0]), accel_at(0.3, 0.0), dt=0.5)
    np.testing.assert_allclose(attitude_filter.angles, [0.21, 0.0], atol=1e-12)


def test_coupled_noise_free_estimate_is_close_to_truth():
    _, error = run("sinusoidal", coupled=True)
    assert np.abs(error).max() < 0.01


def test_independent_model_error_vanishes_for_single_axis_motion():
    """pitch 가 0 이면 두 운동 모델이 같으므로 표준 형태도 실제값에 근접한다."""
    config = SimulationConfig()
    motion = MotionConfig(pitch_sines=())
    truth = simulate_dynamics(generate_attitude(motion, config), config)
    imu = simulate_imu(truth, IDEAL, seed=0)
    estimate = run_filter(make_filter(), imu.time, imu.gyro, imu.accel)
    assert np.abs(attitude_error_deg(estimate.angles, truth.angles[:, :2])).max() < 0.01


def test_alpha_limits():
    """alpha=0 은 가속도계만, alpha=1 은 자이로 적분만 사용한다."""
    config = SimulationConfig(duration=10.0)
    truth = simulate_dynamics(generate_attitude(MotionConfig(), config), config)
    imu = simulate_imu(truth, ImuConfig(), seed=2)
    accel_only = run_filter(make_filter(alpha=0.0), imu.time, imu.gyro, imu.accel)
    np.testing.assert_allclose(accel_only.angles, accel_to_angles(imu.accel), atol=1e-12)
    gyro_only = run_filter(make_filter(alpha=1.0), imu.time, imu.gyro, imu.accel)
    increments = 0.5 * (imu.gyro[1:, :2] + imu.gyro[:-1, :2]) * 0.01
    expected = accel_to_angles(imu.accel[0]) + np.cumsum(increments, axis=0)
    np.testing.assert_allclose(gyro_only.angles[1:], expected, atol=1e-10)


@pytest.mark.parametrize("alpha", [0.9, 0.98, 0.995])
def test_constant_bias_gives_theoretical_offset(alpha):
    """정상 상태 오차 = b * alpha * dt / (1 - alpha)."""
    biased = replace(IDEAL, gyro_bias_deg=(1.0, -0.5, 0.0))
    _, error = run(imu_config=biased, alpha=alpha)
    expected = np.array([1.0, -0.5]) * alpha * 0.01 / (1 - alpha)
    np.testing.assert_allclose(error[-1], expected, rtol=1e-6)


@pytest.mark.parametrize("alpha", [0.95, 0.98, 0.995])
def test_noise_level_matches_theory(alpha):
    """분산 = [(alpha dt sigma_g)^2 + ((1-alpha) sigma_acc)^2] / (1 - alpha^2)."""
    imu_config = ImuConfig(gyro_noise_std_deg=3.0)  # 두 항이 모두 보이도록 자이로 노이즈를 키운다
    _, error = run(imu_config=imu_config, alpha=alpha, duration=600.0)
    accel_std = np.degrees(imu_config.accel_noise_std / GRAVITY)
    expected = np.sqrt(((alpha * 0.01 * 3.0) ** 2 + ((1 - alpha) * accel_std) ** 2)
                       / (1 - alpha**2))
    np.testing.assert_allclose(error[2000:].std(axis=0), expected, rtol=0.1)


def test_roll_crosses_180_degrees():
    """roll 이 180도를 넘어도 추정값이 반대 방향으로 돌아가지 않는다."""
    rate, dt = np.radians(90.0), 0.01
    time = np.arange(401) * dt
    roll = rate * time
    accel = np.stack([accel_at(angle, 0.0) for angle in roll])
    gyro = np.tile([rate, 0.0, 0.0], (time.size, 1))
    estimate = run_filter(make_filter(), time, gyro, accel)
    np.testing.assert_allclose(wrap_angle(estimate.angles[:, 0] - roll), 0, atol=1e-9)
    assert (np.abs(estimate.angles) <= np.pi).all()


@pytest.mark.parametrize("coupled", [False, True])
def test_output_is_finite_and_reproducible(coupled):
    noisy = ImuConfig(gyro_bias_deg=(1.0, 1.0, 0.0), vibration_amplitude=1.0,
                      accel_outlier_probability=0.05, noise_shape="skewed")
    arguments = dict(kind="rapid", imu_config=noisy, coupled=coupled, seed=4,
                     translation_mode="flight")
    first, _ = run(**arguments)
    second, _ = run(**arguments)
    assert np.isfinite(first.angles).all()
    assert np.isnan(first.gyro_bias).all()
    assert first.step_time > 0
    np.testing.assert_array_equal(first.angles, second.angles)
