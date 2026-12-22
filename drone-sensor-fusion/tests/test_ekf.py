"""공용 결합 모델과 EKF 검증. 수치 미분, FilterPy, 일관성 검사와 비교한다."""

from dataclasses import replace

import numpy as np
import pytest
from filterpy.kalman import ExtendedKalmanFilter as FilterPyEKF

from config.parameters import GRAVITY, FilterConfig, ImuConfig, MotionConfig, SimulationConfig
from evaluation.metrics import attitude_error_deg, rmse
from filters import model
from filters.common import run_filter
from filters.ekf import ExtendedKalmanFilter, measurement_jacobian, transition_jacobian
from filters.kalman import KalmanFilter
from simulation.dynamics import simulate_dynamics
from simulation.imu_simulator import simulate_imu, specific_force
from simulation.motion_generator import generate_attitude

DT = 0.01
IDEAL = ImuConfig(gyro_noise_std_deg=0.0, accel_noise_std=0.0)


def make_data(motion=MotionConfig(), imu_config=ImuConfig(), seed=0, **simulation):
    config = SimulationConfig(**simulation)
    truth = simulate_dynamics(generate_attitude(motion, config), config)
    return truth, simulate_imu(truth, imu_config, seed)


def run(truth, imu, attitude_filter=None):
    attitude_filter = attitude_filter or ExtendedKalmanFilter(FilterConfig())
    estimate = run_filter(attitude_filter, imu.time, imu.gyro, imu.accel)
    return estimate, attitude_error_deg(estimate.angles, truth.angles[:, :2])


def numeric_jacobian(function, x, step=1e-6):
    columns = [(function(x + d) - function(x - d)) / (2 * step) for d in step * np.eye(x.size)]
    return np.stack(columns, axis=1)


def random_states(count=30):
    rng = np.random.default_rng(0)
    return np.column_stack([rng.uniform(-3, 3, count), rng.uniform(-1.2, 1.2, count),
                            rng.normal(0, 0.05, (count, 2))]), rng.normal(0, 3, (count, 3))


def test_model_matches_simulation():
    """필터 모델과 시뮬레이터가 따로 작성한 식이 서로 일치한다."""
    truth, _ = make_data(imu_config=IDEAL)
    states = np.column_stack([truth.angles[:, :2], np.zeros((truth.time.size, 2))])
    np.testing.assert_allclose(model.measurement(states), specific_force(truth), atol=1e-12)

    trajectory = generate_attitude(MotionConfig(), SimulationConfig())
    for k in range(0, 6000, 500):
        moved = model.transition(states[k], truth.angular_velocity[k], 1.0) - states[k]
        np.testing.assert_allclose(moved[:2], trajectory.angle_rates[k, :2], atol=1e-12)


def test_model_is_vectorised():
    states, gyro = random_states()
    np.testing.assert_allclose(model.transition(states, gyro[0], DT),
                               [model.transition(x, gyro[0], DT) for x in states])
    np.testing.assert_allclose(model.measurement(states), [model.measurement(x) for x in states])


def test_jacobians_match_numeric_derivatives():
    for x, gyro in zip(*random_states()):
        np.testing.assert_allclose(
            transition_jacobian(x, gyro, DT),
            numeric_jacobian(lambda s: model.transition(s, gyro, DT), x), atol=1e-7)
        np.testing.assert_allclose(
            measurement_jacobian(x), numeric_jacobian(model.measurement, x), atol=1e-7)


def test_normalized_accel_keeps_direction():
    accel = np.random.default_rng(0).normal(0, 10, (20, 3))
    z = model.normalize_accel(accel)
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), GRAVITY)
    np.testing.assert_allclose(np.cross(z, accel), 0, atol=1e-12)
    assert ((z * accel).sum(axis=1) > 0).all()
    np.testing.assert_array_equal(model.normalize_accel(np.zeros(3)), 0)


def test_estimate_ignores_accel_magnitude():
    _, imu = make_data(duration=5.0)
    scale = np.random.default_rng(0).uniform(0.5, 2.0, (imu.time.size, 1))
    first, second = (run_filter(ExtendedKalmanFilter(FilterConfig()), imu.time, imu.gyro, accel)
                     for accel in (imu.accel, scale * imu.accel))
    np.testing.assert_allclose(first.angles, second.angles, atol=1e-12)


@pytest.mark.parametrize("pitch", [-1.0, 0.0, 0.7])
def test_process_noise(pitch):
    config = FilterConfig()
    Q = model.process_noise(pitch, DT, config)
    np.testing.assert_allclose(Q, Q.T)
    assert np.linalg.eigvalsh(Q).min() > 0
    walk = config.gyro_bias_walk_rad**2 * DT**3 / 3
    angle = (config.gyro_noise_std_rad * DT) ** 2
    np.testing.assert_allclose(Q[0, 0], angle / np.cos(pitch) ** 2 + walk)
    np.testing.assert_allclose(Q[1, 1], angle + walk)
    np.testing.assert_allclose([Q[0, 1], Q[0, 3], Q[1, 2], Q[2, 3]], 0)


def test_matches_filterpy():
    config = FilterConfig()
    _, imu = make_data(MotionConfig(kind="rapid"), ImuConfig(gyro_bias_deg=(1.0, -0.5, 0.0)),
                       duration=20.0)
    ours = ExtendedKalmanFilter(config)
    ours.initialize(imu.accel[0])
    reference = FilterPyEKF(dim_x=4, dim_z=3)
    reference.x, reference.P = ours.x.copy(), ours.P.copy()
    reference.R = model.measurement_noise(config)
    for k in range(1, imu.time.size):
        gyro = 0.5 * (imu.gyro[k - 1] + imu.gyro[k])
        ours.step(gyro, imu.accel[k], DT)
        F = transition_jacobian(reference.x, gyro, DT)
        reference.P = F @ reference.P @ F.T + model.process_noise(reference.x[1], DT, config)
        reference.x = model.transition(reference.x, gyro, DT)
        reference.update(model.normalize_accel(imu.accel[k]), measurement_jacobian,
                         model.measurement)
        np.testing.assert_allclose(ours.x, reference.x, atol=1e-10)
        np.testing.assert_allclose(ours.P, reference.P, rtol=1e-6, atol=1e-14)


def test_noise_free_two_axis_motion_is_tracked():
    estimate, error = run(*make_data(imu_config=IDEAL))
    assert np.abs(error).max() < 0.02
    assert np.degrees(np.abs(estimate.gyro_bias)).max() < 0.02


def test_constant_bias_is_estimated_during_motion():
    biased = replace(IDEAL, gyro_bias_deg=(1.0, -0.5, 0.0))
    estimate, error = run(*make_data(imu_config=biased))
    np.testing.assert_allclose(np.degrees(estimate.gyro_bias[-1]), [1.0, -0.5], atol=0.02)
    np.testing.assert_allclose(error[-1], 0, atol=0.02)


def test_agrees_with_linear_filter_near_level():
    """작은 단축 운동에서는 비선형성이 사라져 KF 와 거의 같은 추정을 한다."""
    motion = MotionConfig(roll_sines=((2.0, 0.1, 0.0),), pitch_sines=())
    data = make_data(motion)
    ekf, _ = run(*data)
    kf, _ = run(*data, KalmanFilter(FilterConfig()))
    assert rmse(attitude_error_deg(ekf.angles, kf.angles)).max() < 0.005


@pytest.mark.parametrize("kind", ["sinusoidal", "rapid"])
def test_covariance_stays_valid(kind):
    _, imu = make_data(MotionConfig(kind=kind), duration=20.0, translation_mode="flight")
    ekf = ExtendedKalmanFilter(FilterConfig())
    ekf.initialize(imu.accel[0])
    for k in range(1, imu.time.size):
        ekf.step(imu.gyro[k], imu.accel[k], DT)
        np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-16)
        assert np.linalg.eigvalsh(ekf.P).min() > 0


def test_estimation_error_is_consistent_with_covariance():
    """모델이 맞는 두 축 운동에서 NEES 의 평균은 상태 수 4 에 가깝다."""
    base = ImuConfig(gyro_bias_walk_deg=FilterConfig().gyro_bias_walk_deg)
    nees = []
    for seed in range(40):
        bias = np.random.default_rng(seed).normal(0, FilterConfig().initial_bias_std_deg, 2)
        truth, imu = make_data(
            imu_config=replace(base, gyro_bias_deg=(*bias, 0.0)), seed=seed, duration=15.0)
        ekf = ExtendedKalmanFilter(FilterConfig())
        ekf.initialize(imu.accel[0])
        for k in range(1, imu.time.size):
            ekf.step(0.5 * (imu.gyro[k - 1] + imu.gyro[k]), imu.accel[k], DT)
            if k >= 500 and k % 100 == 0:
                error = ekf.x - np.concatenate([truth.angles[k, :2], imu.gyro_bias[k, :2]])
                nees.append(error @ np.linalg.solve(ekf.P, error))
    assert np.mean(nees) == pytest.approx(4.0, abs=0.8)


def test_output_is_finite_and_reproducible():
    noisy = ImuConfig(gyro_bias_deg=(1.0, 1.0, 0.0), vibration_amplitude=1.0,
                      accel_outlier_probability=0.05, noise_shape="skewed")
    data = make_data(MotionConfig(kind="rapid"), noisy, seed=4, translation_mode="flight")
    first, second = run(*data)[0], run(*data)[0]
    assert np.isfinite(first.angles).all()
    assert np.isfinite(first.gyro_bias).all()
    np.testing.assert_array_equal(first.angles, second.angles)
