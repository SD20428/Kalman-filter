"""개발 환경과 설정 파일 검증."""

import importlib
from dataclasses import FrozenInstanceError
from math import pi

import numpy as np
import pytest

from config.parameters import (
    BenchmarkConfig, FilterConfig, ImuConfig, ProjectConfig, SimulationConfig)


@pytest.mark.parametrize("name", ["config", "simulation", "filters", "experiments", "evaluation"])
def test_packages_import(name):
    importlib.import_module(name)


def test_filterpy_works_with_installed_numpy():
    """FilterPy 1.4.5 는 오래된 패키지이므로 교차 검증에 쓸 기능이 실제로 도는지 확인한다."""
    from filterpy.kalman import KalmanFilter, MerweScaledSigmaPoints, UnscentedKalmanFilter

    kf = KalmanFilter(dim_x=2, dim_z=1)
    kf.F, kf.H = np.array([[1, -0.01], [0, 1]]), np.array([[1.0, 0.0]])
    kf.predict()
    kf.update(1.0)
    assert np.isfinite(kf.x).all()

    points = MerweScaledSigmaPoints(n=4, alpha=1.0, beta=2.0, kappa=0.0)
    ukf = UnscentedKalmanFilter(dim_x=4, dim_z=3, dt=0.01, fx=lambda x, dt: x,
                                hx=lambda x: x[:3], points=points)
    ukf.predict()
    ukf.update(np.ones(3))
    assert np.isfinite(ukf.x).all()
    assert (points.Wc >= 0).all()


def test_degree_fields_are_converted():
    assert ImuConfig(gyro_noise_std_deg=180.0).gyro_noise_std_rad == pytest.approx(pi)
    assert ImuConfig(gyro_bias_deg=(90.0, 0.0, 0.0)).gyro_bias_rad == pytest.approx((pi / 2, 0, 0))
    assert FilterConfig(initial_bias_std_deg=180.0).initial_bias_std_rad == pytest.approx(pi)


def test_defaults_match_specification():
    config = ProjectConfig()
    assert config.benchmark.n_runs == 30
    assert len(config.benchmark.evaluation_seeds) == 30
    assert config.simulation.n_samples == 6001


def test_config_is_immutable():
    with pytest.raises(FrozenInstanceError):
        ProjectConfig().simulation.dt = 0.1


@pytest.mark.parametrize("build", [
    lambda: SimulationConfig(dt=0.0),
    lambda: SimulationConfig(max_pitch_deg=90.0),
    lambda: SimulationConfig(translation_mode="unknown"),
    lambda: ImuConfig(accel_noise_std=-1.0),
    lambda: FilterConfig(complementary_alpha=1.5),
    lambda: FilterConfig(accel_noise_std=0.0),
    lambda: BenchmarkConfig(evaluation_seed_start=0),
    lambda: ProjectConfig(simulation=SimulationConfig(duration=3.0)),
])
def test_invalid_config_is_rejected(build):
    with pytest.raises(ValueError):
        build()
