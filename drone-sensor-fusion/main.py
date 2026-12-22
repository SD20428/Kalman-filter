"""프로젝트 진입점. 현재(3단계)는 환경, 기본 설정, 운동과 센서 요약을 출력한다."""

import platform
from dataclasses import asdict, replace
from importlib.metadata import version

import numpy as np

from config.parameters import ProjectConfig
from simulation.dynamics import simulate_dynamics
from simulation.imu_simulator import simulate_imu
from simulation.motion_generator import generate_attitude


def main() -> None:
    print(f"Python {platform.python_version()}")
    for package in ("numpy", "scipy", "matplotlib"):
        print(f"{package} {version(package)}")
    config = ProjectConfig()
    for section, values in asdict(config).items():
        print(f"\n[{section}]")
        for name, value in values.items():
            print(f"  {name} = {value}")

    print("\n운동별 최댓값 (flight 모드)")
    simulation = replace(config.simulation, translation_mode="flight")
    for kind in ("hover", "sinusoidal", "rapid"):
        trajectory = generate_attitude(replace(config.motion, kind=kind), simulation)
        truth = simulate_dynamics(trajectory, simulation)
        roll, pitch, _ = np.degrees(np.abs(truth.angles).max(axis=0))
        rate = np.degrees(np.abs(truth.angular_velocity).max())
        speed = np.linalg.norm(truth.velocity, axis=1).max()
        print(f"  {kind:<10} roll {roll:5.1f} deg, pitch {pitch:5.1f} deg, "
              f"각속도 {rate:5.1f} deg/s, 속력 {speed:4.1f} m/s")

    truth = simulate_dynamics(
        generate_attitude(replace(config.motion, kind="hover"), config.simulation),
        config.simulation)
    imu = simulate_imu(truth, config.imu, seed=0)
    print("\n정지 상태 IMU (seed 0): 평균 / 표준편차, 축 순서 x y z")
    for name, values in (("gyro [deg/s]", np.degrees(imu.gyro)), ("accel [m/s^2]", imu.accel)):
        print(f"  {name:<14} {np.round(values.mean(axis=0), 3)} / {np.round(values.std(axis=0), 3)}")


if __name__ == "__main__":
    main()
