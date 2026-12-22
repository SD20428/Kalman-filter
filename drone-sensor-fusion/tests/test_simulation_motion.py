"""운동 모델 검증. 해석식을 수치 미분, 회전행렬, 외부 ODE 풀이와 비교한다."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from config.parameters import GRAVITY, MotionConfig, SimulationConfig
from simulation.dynamics import rotation_body_to_world, simulate_dynamics, translational_motion
from simulation.motion_generator import generate_attitude

KINDS = ["hover", "sinusoidal", "rapid"]


def constant_tilt(roll_deg=0.0, pitch_deg=0.0):
    """기울기를 일정하게 유지하는 운동."""
    return MotionConfig(kind="rapid", rapid_roll_deg=(roll_deg,), rapid_pitch_deg=(pitch_deg,))


def simulate(motion, **simulation):
    config = SimulationConfig(**simulation)
    return simulate_dynamics(generate_attitude(motion, config), config)


@pytest.mark.parametrize("kind", KINDS)
def test_shapes_and_time(kind):
    truth = simulate(MotionConfig(kind=kind))
    assert truth.time.shape == (6001,)
    assert truth.time[-1] == pytest.approx(60.0)
    for name in ("angles", "angular_velocity", "velocity", "acceleration"):
        values = getattr(truth, name)
        assert values.shape == (6001, 3)
        assert np.isfinite(values).all()


@pytest.mark.parametrize("kind", KINDS)
def test_angle_rates_are_derivatives_of_angles(kind):
    config = SimulationConfig(dt=1e-3, duration=20.0)
    trajectory = generate_attitude(MotionConfig(kind=kind, yaw_rate_deg=20.0), config)
    numeric = np.gradient(trajectory.angles, config.dt, axis=0)[1:-1]
    np.testing.assert_allclose(numeric, trajectory.angle_rates[1:-1], atol=2e-3)


def test_rapid_motion_reaches_targets():
    motion = MotionConfig(kind="rapid")
    truth = simulate(motion)
    just_before_next = np.round((np.arange(6) * 3.0 + 2.9) / 0.01).astype(int)
    held = np.degrees(truth.angles[just_before_next, :2])
    expected = np.column_stack([motion.rapid_roll_deg, motion.rapid_pitch_deg])
    np.testing.assert_allclose(held, expected, atol=1e-9)


def test_rotation_matches_scipy():
    angles = np.random.default_rng(0).uniform(-1.4, 1.4, (50, 3))
    expected = Rotation.from_euler("ZYX", angles[:, ::-1]).as_matrix()
    np.testing.assert_allclose(rotation_body_to_world(angles), expected, atol=1e-12)


@pytest.mark.parametrize("kind", ["sinusoidal", "rapid"])
def test_body_rates_reproduce_attitude(kind):
    """각속도만 회전행렬로 적분해도 원래 자세가 나온다 (yaw 회전 포함)."""
    dt = 1e-3
    truth = simulate(MotionConfig(kind=kind, yaw_rate_deg=20.0), dt=dt, duration=20.0)
    midpoint = 0.5 * (truth.angular_velocity[1:] + truth.angular_velocity[:-1])
    attitude = Rotation.from_euler("ZYX", truth.angles[0, ::-1])
    for step in Rotation.from_rotvec(midpoint * dt):
        attitude = attitude * step
    final = Rotation.from_euler("ZYX", truth.angles[-1, ::-1])
    assert np.degrees((final.inv() * attitude).magnitude()) < 0.01


@pytest.mark.parametrize("kind", KINDS)
def test_quasi_static_has_no_acceleration(kind):
    truth = simulate(MotionConfig(kind=kind))
    assert not truth.acceleration.any()
    assert not truth.velocity.any()


def test_flight_direction_signs():
    """NED/FRD: 기수를 들면 뒤(-x)로, 오른쪽으로 기울이면 오른쪽(+y)으로 가속한다."""
    pitch_up = simulate(constant_tilt(pitch_deg=10), translation_mode="flight").acceleration[0]
    roll_right = simulate(constant_tilt(roll_deg=10), translation_mode="flight").acceleration[0]
    expected = GRAVITY * np.tan(np.radians(10))
    np.testing.assert_allclose(pitch_up, [-expected, 0, 0], atol=1e-12)
    np.testing.assert_allclose(roll_right, [0, expected, 0], atol=1e-12)


def test_constant_tilt_reaches_terminal_velocity():
    truth = simulate(constant_tilt(pitch_deg=20), translation_mode="flight")
    terminal = -GRAVITY * np.tan(np.radians(20)) * 0.5
    np.testing.assert_allclose(truth.velocity[-1], [terminal, 0, 0], atol=1e-9)
    np.testing.assert_allclose(truth.acceleration[-1], 0, atol=1e-9)


def test_flight_matches_independent_ode_solver():
    motion = MotionConfig(kind="sinusoidal", yaw_rate_deg=20.0)
    truth = simulate(motion, translation_mode="flight", duration=20.0)

    def attitude(t):
        roll = sum(np.radians(a) * np.sin(2 * np.pi * f * t) for a, f, _ in motion.roll_sines)
        pitch = sum(np.radians(a) * np.sin(2 * np.pi * f * t) for a, f, _ in motion.pitch_sines)
        return roll, pitch, np.radians(20.0) * t

    def derivative(t, v):
        roll, pitch, yaw = attitude(t)
        down = Rotation.from_euler("ZYX", [yaw, pitch, roll]).apply([0, 0, 1])
        return np.array([0, 0, GRAVITY]) - GRAVITY / down[2] * down - v / 0.5

    reference = solve_ivp(derivative, (0, 20), np.zeros(3), t_eval=truth.time,
                          rtol=1e-10, atol=1e-10).y.T
    np.testing.assert_allclose(truth.velocity, reference, atol=1e-3)


def test_specific_force_without_drag_hides_tilt():
    """항력이 거의 없으면 비력이 기체 z 축에만 나타난다 (설계 문서 4.2절)."""
    truth = simulate(MotionConfig(), translation_mode="flight", drag_time_constant=1e9)
    gravity = np.array([0, 0, GRAVITY])
    rotation = rotation_body_to_world(truth.angles)
    specific_force = np.einsum("nji,nj->ni", rotation, truth.acceleration - gravity)
    np.testing.assert_allclose(specific_force[:, :2], 0, atol=1e-6)


def test_integration_is_stable_for_short_drag_time_constant():
    angles = np.zeros((200, 3))
    angles[:, 1] = 0.2
    velocity, _ = translational_motion(angles, dt=0.01, drag_time_constant=1e-3)
    assert np.abs(velocity).max() <= GRAVITY * np.tan(0.2) * 1e-3 * (1 + 1e-9)


def test_generation_is_deterministic():
    first, second = simulate(MotionConfig()), simulate(MotionConfig())
    np.testing.assert_array_equal(first.angular_velocity, second.angular_velocity)


def test_invalid_motion_is_rejected():
    with pytest.raises(ValueError):
        MotionConfig(kind="unknown")
    with pytest.raises(ValueError):
        MotionConfig(rapid_roll_deg=(0.0,), rapid_pitch_deg=(0.0, 1.0))
    with pytest.raises(ValueError):
        simulate(constant_tilt(pitch_deg=70))
    with pytest.raises(ValueError):
        simulate(constant_tilt(roll_deg=95), translation_mode="flight")
