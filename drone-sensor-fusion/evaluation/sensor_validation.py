"""센서 데이터를 이론값과 비교하고 그래프와 CSV 로 저장한다.

실행: python -m evaluation.sensor_validation
여기서 쓰는 바이어스와 진동 크기는 특성을 확인하기 위한 값이며 실험 A~E 의 조건이 아니다.
"""

import csv
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np
from scipy.signal import welch
from scipy.stats import skew

from config.parameters import GRAVITY, ImuConfig, MotionConfig, SimulationConfig
from evaluation import visualization
from evaluation.metrics import attitude_error_deg
from filters.common import accel_to_angles, euler_rates
from simulation.dynamics import GroundTruth, simulate_dynamics
from simulation.imu_simulator import ImuData, simulate_imu, specific_force
from simulation.motion_generator import generate_attitude

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "sensor_validation"
IDEAL = ImuConfig(gyro_noise_std_deg=0.0, accel_noise_std=0.0)
REST = np.array([0.0, 0.0, -GRAVITY])
STATIC_DURATION = 3600.0  # s


@dataclass(frozen=True)
class Check:
    name: str
    measured: float
    expected: float
    tolerance: float
    unit: str

    @property
    def passed(self) -> bool:
        return bool(abs(self.measured - self.expected) <= self.tolerance)


def make_truth(kind: str, **simulation) -> GroundTruth:
    config = SimulationConfig(**simulation)
    return simulate_dynamics(generate_attitude(MotionConfig(kind=kind), config), config)


def accel_attitude_error(truth: GroundTruth, imu: ImuData) -> np.ndarray:
    """가속도계만으로 계산한 roll, pitch 의 오차 [deg]."""
    return attitude_error_deg(accel_to_angles(imu.accel), truth.angles[:, :2])


def gyro_attitude_error(truth: GroundTruth, imu: ImuData, method: str = "midpoint") -> np.ndarray:
    """실제 초기 자세에서 시작해 자이로만 적분한 roll, pitch 의 오차 [deg].

    method: 'midpoint'(2차 정확도) 또는 'euler'(필터의 상태 전이 모델과 같은 1차 방식).
    """
    rates = 0.5 * (imu.gyro[1:] + imu.gyro[:-1])
    angles = np.empty((truth.time.size, 2))
    angles[0] = truth.angles[0, :2]
    for k, (gyro, dt) in enumerate(zip(rates, np.diff(truth.time))):
        slope = euler_rates(angles[k], gyro)
        if method == "midpoint":
            slope = euler_rates(angles[k] + 0.5 * dt * slope, gyro)
        angles[k + 1] = angles[k] + dt * slope
    return attitude_error_deg(angles, truth.angles[:, :2])


def allan_deviation(rate: np.ndarray, dt: float, cluster_sizes) -> np.ndarray:
    """중첩 Allan 편차. rate: (N, 축 수), 반환: (군집 수, 축 수)."""
    angle = np.vstack([np.zeros(rate.shape[1]), np.cumsum(rate, axis=0) * dt])
    result = []
    for m in cluster_sizes:
        second_difference = angle[2 * m:] - 2 * angle[m:-m] + angle[:-2 * m]
        result.append(np.sqrt((second_difference**2).mean(axis=0) / 2) / (m * dt))
    return np.array(result)


def allan_theory(tau, white_std, walk, dt):
    """백색 노이즈와 랜덤워크의 이론 Allan 편차."""
    return np.sqrt(white_std**2 * dt / tau + walk**2 * tau / 3)


def _check_attitude(checks):
    for kind in ("sinusoidal", "rapid"):
        truth = make_truth(kind)
        imu = simulate_imu(truth, IDEAL, seed=0)
        checks.append(Check(f"noise-free accel attitude, max error ({kind})",
                            np.abs(accel_attitude_error(truth, imu)).max(), 0, 1e-9, "deg"))
        # 적분의 이산화 오차만 남아야 한다.
        checks.append(Check(f"noise-free gyro integration, max error ({kind})",
                            np.abs(gyro_attitude_error(truth, imu)).max(), 0, 0.1, "deg"))


def _check_white_noise(checks, truth, seed):
    config = ImuConfig()
    imu = simulate_imu(truth, config, seed)
    n = truth.time.size
    sensors = (("gyro", np.degrees(imu.gyro), np.zeros(3), config.gyro_noise_std_deg, "deg/s"),
               ("accel", imu.accel, REST, config.accel_noise_std, "m/s^2"))
    for sensor, values, mean, std, unit in sensors:
        for axis, name in enumerate("xyz"):  # 허용치: 표본 오차의 4배
            checks.append(Check(f"{sensor} {name} mean at rest", values[:, axis].mean(),
                                mean[axis], 4 * std / np.sqrt(n), unit))
            checks.append(Check(f"{sensor} {name} noise std", values[:, axis].std(),
                                std, 4 * std / np.sqrt(2 * n), unit))
    angle_std = accel_attitude_error(truth, imu).std(axis=0)
    expected = np.degrees(config.accel_noise_std / GRAVITY)
    for axis, name in enumerate(("roll", "pitch")):
        # 이론값은 소각도 근사이므로 표본 오차에 상대오차 0.2% 를 더한다.
        checks.append(Check(f"accel {name} std at rest", angle_std[axis], expected,
                            expected * (4 / np.sqrt(2 * n) + 0.002), "deg"))


def _check_distributions(checks, truth, seed):
    outlier = ImuConfig(accel_outlier_probability=0.02, accel_outlier_std=1.0)
    configs = (("Gaussian", ImuConfig()), ("Skewed (same std)", ImuConfig(noise_shape="skewed")),
               ("Gaussian + 2% outliers", outlier))
    samples = {title: ((simulate_imu(truth, config, seed).accel - REST)
                       / config.accel_noise_std).ravel() for title, config in configs}
    checks.append(Check("skewness, gaussian", skew(samples["Gaussian"]), 0, 0.02, "-"))
    checks.append(Check("skewness, skewed", skew(samples["Skewed (same std)"]), 2, 0.1, "-"))
    checks.append(Check("std, skewed / nominal", samples["Skewed (same std)"].std(), 1, 0.01, "-"))
    expected = np.sqrt(1 + 0.02 * (outlier.accel_outlier_std / outlier.accel_noise_std) ** 2)
    checks.append(Check("std, with outliers / nominal",
                        samples["Gaussian + 2% outliers"].std(), expected, 0.02, "-"))
    return list(samples.items())


def _check_allan(checks, truth, seed, dt):
    config = ImuConfig(gyro_bias_walk_deg=0.02)
    rate = np.degrees(simulate_imu(truth, config, seed).gyro[:, :2])
    sizes = np.unique(np.logspace(0, 4, 25).astype(int))
    tau = sizes * dt
    measured = np.sqrt((allan_deviation(rate, dt, sizes) ** 2).mean(axis=1))
    theory = allan_theory(tau, config.gyro_noise_std_deg, config.gyro_bias_walk_deg, dt)
    for target, tolerance in ((0.1, 0.03), (30.0, 0.25)):  # 긴 구간일수록 독립 표본이 적다
        index = np.argmin(np.abs(tau - target))
        checks.append(Check(f"gyro Allan deviation at {tau[index]:.2f} s", measured[index],
                            theory[index], tolerance * theory[index], "deg/s"))
    return tau, measured, theory


def _check_spectrum(checks, truth, seed, dt):
    config = ImuConfig(vibration_amplitude=0.5)
    vibration = simulate_imu(truth, config, seed).accel[:, 0]
    frequency, density = welch(vibration, fs=1 / dt, nperseg=2000)
    frequency, density = frequency[1:-1], density[1:-1]  # DC 와 나이퀴스트 제외
    level = 2 * config.accel_noise_std**2 * dt
    peaks = np.zeros_like(frequency, dtype=bool)
    for peak in config.vibration_frequencies_hz:
        near = np.abs(frequency - peak) < 0.5
        peaks |= near
        power = (density[near] - level).sum() * (frequency[1] - frequency[0])
        checks.append(Check(f"vibration amplitude at {peak:g} Hz", np.sqrt(2 * power),
                            config.vibration_amplitude, 0.01, "m/s^2"))
    checks.append(Check("accel white noise PSD", density[~peaks].mean(), level,
                        0.02 * level, "(m/s^2)^2/Hz"))
    return frequency, density, level


def run_checks(seed: int = 0):
    """모든 검사와, 그래프에 쓸 데이터를 반환한다."""
    checks: list[Check] = []
    static = make_truth("hover", duration=STATIC_DURATION)
    dt = SimulationConfig().dt
    _check_attitude(checks)
    _check_white_noise(checks, static, seed)
    distributions = _check_distributions(checks, static, seed)
    allan = _check_allan(checks, static, seed, dt)
    spectrum = _check_spectrum(checks, static, seed, dt)
    return checks, distributions, allan, spectrum


def save_checks(checks: list[Check], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([field.name for field in fields(Check)] + ["passed"])
        writer.writerows(astuple(check) + (check.passed,) for check in checks)
    return path


def _plot_time_series(output_dir, seed):
    truth = make_truth("sinusoidal")
    imu = simulate_imu(truth, ImuConfig(), seed)
    window = truth.time <= 30
    overview = visualization.plot_imu_overview(
        truth.time[window], np.degrees(imu.gyro[window]),
        np.degrees(truth.angular_velocity[window]), imu.accel[window],
        specific_force(truth)[window], output_dir / "imu_overview.png")

    biased = ImuConfig(gyro_bias_deg=(0.5, -0.3, 0.0), gyro_bias_walk_deg=0.02)
    cases = []
    for title, kind, mode in (("slow motion, no linear acceleration", "sinusoidal", "quasi_static"),
                              ("rapid flight with drag", "rapid", "flight")):
        truth = make_truth(kind, translation_mode=mode)
        imu = simulate_imu(truth, biased, seed)
        cases.append((title, truth.time, accel_attitude_error(truth, imu),
                      gyro_attitude_error(truth, imu)))
    errors = visualization.plot_single_sensor_errors(
        cases, output_dir / "single_sensor_errors.png")
    return [overview, errors], cases


def main(output_dir: Path = OUTPUT_DIR, seed: int = 0) -> bool:
    checks, distributions, allan, spectrum = run_checks(seed)
    paths = [save_checks(checks, output_dir / "checks.csv")]
    figures, cases = _plot_time_series(output_dir, seed)
    paths += figures
    paths.append(visualization.plot_noise_distributions(
        distributions, output_dir / "noise_distributions.png"))
    paths.append(visualization.plot_noise_characteristics(
        allan, spectrum, output_dir / "noise_characteristics.png"))

    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"{status}  {check.name:<52} {check.measured:11.5g}  "
              f"기대값 {check.expected:9.5g} ± {check.tolerance:.2g} {check.unit}")
    print(f"\n{sum(check.passed for check in checks)}/{len(checks)} 통과")
    print("\n센서 하나만 쓸 때의 RMS 오차 [deg] (roll, pitch)")
    for title, _, accel_error, gyro_error in cases:
        for name, error in (("accel", accel_error), ("gyro", gyro_error)):
            print(f"  {title:<38} {name:<6} {np.round(np.sqrt((error**2).mean(axis=0)), 2)}")
    print("\n저장한 파일")
    for path in paths:
        print(f"  {path}")
    return all(check.passed for check in checks)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
