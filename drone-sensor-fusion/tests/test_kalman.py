"""KF 검증. 이론값, Riccati 해, FilterPy 와 비교한다."""

from dataclasses import replace

import numpy as np
import pytest
from filterpy.kalman import KalmanFilter as FilterPyKalman
from scipy.linalg import solve_discrete_are

from config.parameters import GRAVITY, FilterConfig, ImuConfig, MotionConfig, SimulationConfig
from evaluation.metrics import attitude_error_deg
from filters.common import accel_to_angles, run_filter, wrap_angle
from filters.kalman import AxisKalmanFilter, KalmanFilter, axis_process_noise
from simulation.dynamics import simulate_dynamics
from simulation.imu_simulator import simulate_imu
from simulation.motion_generator import generate_attitude

DT = 0.01
IDEAL = ImuConfig(gyro_noise_std_deg=0.0, accel_noise_std=0.0)


def make_data(motion=MotionConfig(), imu_config=ImuConfig(), seed=0, **simulation):
    config = SimulationConfig(**simulation)
    truth = simulate_dynamics(generate_attitude(motion, config), config)
    return truth, simulate_imu(truth, imu_config, seed)


def run(truth, imu, coupled=False):
    estimate = run_filter(KalmanFilter(FilterConfig(), coupled), imu.time, imu.gyro, imu.accel)
    return estimate, attitude_error_deg(estimate.angles, truth.angles[:, :2])


def test_single_step_matches_hand_calculation():
    """P0 = I, R = 1, Q ~ 0, dt = 1: 예측 P = [[2, -1], [-1, 1]], K = [2/3, -1/3]."""
    axis = AxisKalmanFilter(FilterConfig())
    axis.gyro_noise_std = axis.bias_walk = 0.0
    axis.P, axis.R = np.eye(2), np.eye(1)
    axis.predict(rate=0.5, dt=1.0)
    np.testing.assert_allclose(axis.x, [0.5, 0.0])
    np.testing.assert_allclose(axis.P, [[2, -1], [-1, 1]])
    axis.update(0.8)
    np.testing.assert_allclose(axis.x, [0.5 + 0.3 * 2 / 3, -0.1])
    np.testing.assert_allclose(axis.P, [[2 / 3, -1 / 3], [-1 / 3, 2 / 3]])


def test_matches_filterpy():
    """상태와 공분산이 같은 모델의 FilterPy 결과와 수치 오차 안에서 같다."""
    config = FilterConfig()
    _, imu = make_data(imu_config=ImuConfig(gyro_bias_deg=(1.0, -0.5, 0.0)), duration=20.0)
    measured = accel_to_angles(imu.accel)
    rates = 0.5 * (imu.gyro[1:] + imu.gyro[:-1])

    ours = KalmanFilter(config)
    ours.initialize(imu.accel[0])
    references = []
    for angle in measured[0]:
        reference = FilterPyKalman(dim_x=2, dim_z=1, dim_u=1)
        reference.x = np.array([[angle], [0.0]])
        reference.P = np.diag([config.initial_angle_std_rad, config.initial_bias_std_rad]) ** 2
        reference.F = np.array([[1, -DT], [0, 1]])
        reference.B = np.array([[DT], [0]])
        reference.H = np.array([[1.0, 0.0]])
        reference.Q = axis_process_noise(DT, config.gyro_noise_std_rad, config.gyro_bias_walk_rad)
        reference.R = np.array([[(config.accel_noise_std / GRAVITY) ** 2]])
        references.append(reference)

    for k, rate in enumerate(rates, start=1):
        ours.step(rate, imu.accel[k], imu.time[k] - imu.time[k - 1])
        for index, reference in enumerate(references):
            reference.predict(u=np.array([[rate[index]]]))
            reference.update(measured[k, index])
            np.testing.assert_allclose(ours.axes[index].x, reference.x[:, 0], atol=1e-10)
            np.testing.assert_allclose(ours.axes[index].P, reference.P, rtol=1e-7, atol=1e-15)


def test_covariance_converges_to_riccati_solution():
    config = FilterConfig()
    axis = AxisKalmanFilter(config)
    for _ in range(60_000):
        axis.predict(0.0, DT)
        axis.update(0.0)
    axis.predict(0.0, DT)
    F = np.array([[1, -DT], [0, 1]])
    Q = axis_process_noise(DT, config.gyro_noise_std_rad, config.gyro_bias_walk_rad)
    # 값이 매우 작아 R 로 나눈 뒤 푼다.
    r = axis.R[0, 0]
    expected = r * solve_discrete_are(F.T, axis.H.T, Q / r, np.eye(1))
    np.testing.assert_allclose(axis.P, expected, rtol=1e-5)


@pytest.mark.parametrize("kind", ["sinusoidal", "rapid"])
def test_covariance_stays_valid(kind):
    _, imu = make_data(MotionConfig(kind=kind), duration=20.0)
    kalman = KalmanFilter(FilterConfig())
    kalman.initialize(imu.accel[0])
    for k in range(1, imu.time.size):
        kalman.step(imu.gyro[k], imu.accel[k], DT)
        for axis in kalman.axes:
            np.testing.assert_allclose(axis.P, axis.P.T, rtol=1e-9)
            assert np.linalg.eigvalsh(axis.P).min() > 0


def test_noise_free_single_axis_motion_is_tracked():
    estimate, error = run(*make_data(MotionConfig(pitch_sines=()), IDEAL))
    assert np.abs(error).max() < 0.01
    assert np.degrees(np.abs(estimate.gyro_bias)).max() < 0.01


def test_coupled_input_tracks_two_axis_motion():
    data = make_data(MotionConfig(), IDEAL)
    independent = np.abs(run(*data)[1]).max()
    coupled = np.abs(run(*data, coupled=True)[1]).max()
    assert coupled < 0.02 < independent


def test_constant_bias_is_estimated():
    biased = replace(IDEAL, gyro_bias_deg=(1.0, -0.5, 0.0))
    estimate, error = run(*make_data(MotionConfig(kind="hover"), biased))
    np.testing.assert_allclose(np.degrees(estimate.gyro_bias[-1]), [1.0, -0.5], atol=0.01)
    np.testing.assert_allclose(error[-1], 0, atol=0.01)


def test_estimation_error_is_consistent_with_covariance():
    """모델이 맞는 조건에서 정규화 오차 제곱(NEES)의 평균은 상태 수 2 에 가깝다."""
    imu_config = ImuConfig(gyro_bias_walk_deg=FilterConfig().gyro_bias_walk_deg)
    bias_std = FilterConfig().initial_bias_std_deg
    nees = []
    for seed in range(40):
        bias = np.random.default_rng(seed).normal(0, bias_std, 2)
        config = replace(imu_config, gyro_bias_deg=(*bias, 0.0))
        _, imu = make_data(MotionConfig(kind="hover"), config, seed, duration=15.0)
        kalman = KalmanFilter(FilterConfig())
        kalman.initialize(imu.accel[0])
        for k in range(1, imu.time.size):
            kalman.step(0.5 * (imu.gyro[k - 1] + imu.gyro[k]), imu.accel[k], DT)
            if k >= 500 and k % 100 == 0:
                for index, axis in enumerate(kalman.axes):
                    error = axis.x - [0.0, imu.gyro_bias[k, index]]
                    nees.append(error @ np.linalg.solve(axis.P, error))
    assert np.mean(nees) == pytest.approx(2.0, abs=0.5)


def test_roll_crosses_180_degrees():
    rate = np.radians(90.0)
    time = np.arange(401) * DT
    roll = rate * time
    accel = GRAVITY * np.column_stack([np.zeros_like(roll), -np.sin(roll), -np.cos(roll)])
    gyro = np.tile([rate, 0.0, 0.0], (time.size, 1))
    estimate = run_filter(KalmanFilter(FilterConfig()), time, gyro, accel)
    np.testing.assert_allclose(wrap_angle(estimate.angles[:, 0] - roll), 0, atol=1e-9)


@pytest.mark.parametrize("coupled", [False, True])
def test_output_is_finite_and_reproducible(coupled):
    noisy = ImuConfig(gyro_bias_deg=(1.0, 1.0, 0.0), vibration_amplitude=1.0,
                      accel_outlier_probability=0.05, noise_shape="skewed")
    data = make_data(MotionConfig(kind="rapid"), noisy, seed=4, translation_mode="flight")
    first, second = run(*data, coupled)[0], run(*data, coupled)[0]
    assert np.isfinite(first.angles).all()
    assert np.isfinite(first.gyro_bias).all()
    np.testing.assert_array_equal(first.angles, second.angles)
