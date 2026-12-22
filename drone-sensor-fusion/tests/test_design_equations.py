"""docs/DESIGN.md 의 수식을 구현 코드와 독립적으로 검증한다.

기호 계산(SymPy)으로 부호와 Jacobian 을, 수치 계산으로 설계 판단의 근거를 확인한다.
좌표계: 세계 NED, 기체 FRD, 오일러각 ZYX, 내부 단위 rad / s / m.
"""

import numpy as np
import pytest
import sympy as sp

G = 9.80665
phi, theta, psi = sp.symbols("phi theta psi", real=True)
p, q, r, bx, by, dt, g = sp.symbols("p q r b_x b_y dt g", real=True)
c, s, t = sp.cos, sp.sin, sp.tan

RX = sp.Matrix([[1, 0, 0], [0, c(phi), -s(phi)], [0, s(phi), c(phi)]])
RY = sp.Matrix([[c(theta), 0, s(theta)], [0, 1, 0], [-s(theta), 0, c(theta)]])
RZ = sp.Matrix([[c(psi), -s(psi), 0], [s(psi), c(psi), 0], [0, 0, 1]])
R_WB = RZ * RY * RX

H_ACCEL = g * sp.Matrix([s(theta), -s(phi) * c(theta), -c(phi) * c(theta)])
T_EULER = sp.Matrix([[1, s(phi) * t(theta), c(phi) * t(theta)], [0, c(phi), -s(phi)]])


def is_zero(expr) -> bool:
    return sp.simplify(expr) == sp.zeros(*expr.shape)


def test_body_rates_match_rotation_derivative():
    """[w]x = R^T dR/dt 에서 얻은 각속도가 설계 문서의 역운동학과 같다."""
    dphi, dtheta, dpsi = sp.symbols("dphi dtheta dpsi", real=True)
    r_dot = R_WB.diff(phi) * dphi + R_WB.diff(theta) * dtheta + R_WB.diff(psi) * dpsi
    skew = R_WB.T * r_dot
    omega = sp.Matrix([skew[2, 1], skew[0, 2], skew[1, 0]])
    expected = sp.Matrix([
        dphi - dpsi * s(theta),
        dtheta * c(phi) + dpsi * c(theta) * s(phi),
        -dtheta * s(phi) + dpsi * c(theta) * c(phi),
    ])
    assert is_zero(omega - expected)
    assert is_zero(T_EULER * expected - sp.Matrix([dphi, dtheta]))


def test_static_specific_force_sign():
    """정지 상태의 f_b = R_bw (0 - g_w) 가 h(x) 와 같고, 수평이면 [0, 0, -g] 이다."""
    f_b = R_WB.T * (-sp.Matrix([0, 0, g]))
    assert is_zero(f_b - H_ACCEL)
    assert H_ACCEL.subs({phi: 0, theta: 0}) == sp.Matrix([0, 0, -g])


@pytest.mark.parametrize("roll_deg", [-150, -45, 0, 30, 120])
@pytest.mark.parametrize("pitch_deg", [-70, 0, 25])
def test_accel_angles_recover_attitude(roll_deg, pitch_deg):
    a, b = np.radians([roll_deg, pitch_deg])
    f = G * np.array([np.sin(b), -np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b)])
    roll = np.arctan2(-f[1], -f[2])
    pitch = np.arctan2(f[0], np.hypot(f[1], f[2]))
    np.testing.assert_allclose([roll, pitch], [a, b], atol=1e-12)


def _process_jacobian():
    x = sp.Matrix([phi, theta, bx, by])
    rates = T_EULER * sp.Matrix([p - bx, q - by, r])
    f = sp.Matrix([phi + dt * rates[0], theta + dt * rates[1], bx, by])
    return f.jacobian(x)


def test_process_jacobian():
    qc = q - by
    documented = sp.Matrix([
        [1 + dt * (qc * c(phi) - r * s(phi)) * t(theta),
         dt * (qc * s(phi) + r * c(phi)) / c(theta) ** 2, -dt, -dt * s(phi) * t(theta)],
        [-dt * (qc * s(phi) + r * c(phi)), 1, 0, -dt * c(phi)],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    assert is_zero(_process_jacobian() - documented)


def test_measurement_jacobian():
    documented = g * sp.Matrix([
        [0, c(theta), 0, 0],
        [-c(phi) * c(theta), s(phi) * s(theta), 0, 0],
        [s(phi) * c(theta), c(phi) * s(theta), 0, 0],
    ])
    assert is_zero(H_ACCEL.jacobian([phi, theta, bx, by]) - documented)


def test_gyro_noise_maps_to_diagonal_angle_noise():
    assert is_zero(T_EULER * T_EULER.T - sp.diag(1 / c(theta) ** 2, 1))


def test_bias_random_walk_covariance():
    """Q = integral of Phi(tau) L L^T Phi(tau)^T, dphi/dt = -b, db/dt = w."""
    tau = sp.symbols("tau", positive=True)
    column = sp.Matrix([-tau, 1])
    q_d = (column * column.T).applyfunc(lambda e: sp.integrate(e, (tau, 0, dt)))
    assert is_zero(q_d - sp.Matrix([[dt**3 / 3, -(dt**2) / 2], [-(dt**2) / 2, dt]]))


def test_observability_at_hover():
    """수평 호버에서 b_x, b_y 는 관측 가능하지만 b_z 를 상태에 넣으면 관측 불가능하다."""
    bz = sp.symbols("b_z", real=True)
    x = sp.Matrix([phi, theta, bx, by, bz])
    rates = T_EULER * sp.Matrix([p - bx, q - by, r - bz])
    f = sp.Matrix([phi + dt * rates[0], theta + dt * rates[1], bx, by, bz])
    hover = {phi: 0, theta: 0, p: 0, q: 0, r: 0, bx: 0, by: 0, bz: 0, dt: 0.01, g: G}
    f5 = np.array(f.jacobian(x).subs(hover), float)
    h5 = np.array(H_ACCEL.jacobian(x).subs(hover), float)

    def rank(n):
        a, h = f5[:n, :n], h5[:, :n]
        return np.linalg.matrix_rank(
            np.vstack([h @ np.linalg.matrix_power(a, k) for k in range(n)]))

    assert rank(4) == 4
    assert rank(5) == 4


def test_drag_free_quadrotor_accelerometer_is_blind_to_tilt():
    """추력과 중력만 있으면 기체 자세와 무관하게 f_b = [0, 0, -T/m] 이다."""
    thrust = sp.symbols("T_m", positive=True)
    gravity = sp.Matrix([0, 0, g])
    accel_w = gravity + R_WB * sp.Matrix([0, 0, -thrust])
    assert is_zero(R_WB.T * (accel_w - gravity) - sp.Matrix([0, 0, -thrust]))


def test_altitude_hold_acceleration():
    """T/m = g/(cos phi cos theta), psi=0 이면 a_w = g[-tan theta, tan phi/cos theta, 0]."""
    accel = sp.Matrix([0, 0, g]) + R_WB * sp.Matrix([0, 0, -g / (c(phi) * c(theta))])
    expected = g * sp.Matrix([-t(theta), t(phi) / c(theta), 0])
    assert is_zero(accel.subs(psi, 0) - expected)


def pitch_visibility(period_s: float, drag_tau_s: float) -> float:
    """작은 사인 pitch 에서 가속도계로 보이는 기울기의 진폭 / 실제 진폭.

    dv/dt = -g*theta - v/tau, f_x = dv/dt + g*theta = -v/tau 의 전달함수 크기.
    """
    w = 2 * np.pi / period_s
    return 1 / np.hypot(1.0, w * drag_tau_s)


def test_drag_visibility_formula_matches_integration():
    period, tau, step = 4.0, 0.5, 1e-3
    time = np.arange(0, 40, step)
    pitch = 0.01 * np.sin(2 * np.pi * time / period)
    v = np.zeros_like(time)
    for k in range(1, time.size):
        v[k] = v[k - 1] + step * (-G * pitch[k - 1] - v[k - 1] / tau)
    apparent = -v / tau / G
    ratio = np.abs(apparent[time > 20]).max() / 0.01
    assert ratio == pytest.approx(pitch_visibility(period, tau), rel=0.01)


def integrate_gyro(sampling: str, coupled: bool = True, step: float = 0.01):
    """무잡음 자이로만 적분했을 때의 최대 자세 오차 [deg]. (roll, pitch)"""
    time = np.arange(0, 60 + step / 2, step)
    amp, w1, w2 = np.radians(30.0), 2 * np.pi * 0.5, 2 * np.pi * 0.35
    roll, pitch = amp * np.sin(w1 * time), amp * np.sin(w2 * time)
    droll, dpitch = amp * w1 * np.cos(w1 * time), amp * w2 * np.cos(w2 * time)
    gyro = np.stack([droll, dpitch * np.cos(roll), -dpitch * np.sin(roll)], axis=1)
    est = np.zeros((time.size, 2))
    for k in range(1, time.size):
        w = gyro[k] if sampling == "endpoint" else 0.5 * (gyro[k - 1] + gyro[k])
        a, b = est[k - 1]
        if coupled:
            rate = np.array([
                w[0] + (w[1] * np.sin(a) + w[2] * np.cos(a)) * np.tan(b),
                w[1] * np.cos(a) - w[2] * np.sin(a)])
        else:
            rate = w[:2]
        est[k] = est[k - 1] + step * rate
    return np.degrees(np.abs(est - np.stack([roll, pitch], axis=1)).max(axis=0))


def test_averaged_gyro_reduces_discretisation_error():
    endpoint = integrate_gyro("endpoint").max()
    averaged = integrate_gyro("average").max()
    assert averaged < endpoint


if __name__ == "__main__":  # 설계 문서에 인용한 수치를 출력
    for mode in ("endpoint", "average"):
        print(f"coupled, {mode}: {integrate_gyro(mode)} deg")
    print(f"independent, average: {integrate_gyro('average', coupled=False)} deg")
    for tau_d in (0.1, 0.5, 2.0):
        print(tau_d, [(T, round(pitch_visibility(T, tau_d), 3)) for T in (1, 5, 20, 60)])
