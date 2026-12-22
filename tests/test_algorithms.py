"""다섯 알고리즘 검증."""

import numpy as np
import pytest
from filterpy.kalman import ExtendedKalmanFilter as RefEKF
from filterpy.kalman import KalmanFilter as RefKF
from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman import UnscentedKalmanFilter as RefUKF

import compare
from algorithms.common import make_model
from algorithms.complementary import ComplementaryFilter
from algorithms.ekf import ExtendedKalmanFilter
from algorithms.kalman import KalmanFilter
from algorithms.particle import ParticleFilter
from algorithms.ukf import UnscentedKalmanFilter
from sensors import SCENARIOS, record

ALL = pytest.mark.parametrize("scenario", SCENARIOS.values(), ids=SCENARIOS)
KALMAN_FAMILY = (KalmanFilter, ExtendedKalmanFilter, UnscentedKalmanFilter)


def quiet(scenario):
    return {c.key: c.default if c.group == "filter" else 0.0 for c in scenario.controls}


def reference_step(kind, model):
    """같은 모델의 FilterPy 필터와 한 스텝 실행 함수."""
    if kind is UnscentedKalmanFilter:
        ref = RefUKF(2, 1, model.dt, hx=lambda x: np.atleast_1d(model.h(x[0])),
                     fx=lambda x, dt, u: model.F @ x + model.B * u,
                     points=MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0))
        ref.R = np.array([[model.measurement_std**2]])

        def step(u, z):
            ref.predict(u=u)
            # 1.4.5 는 예측 때 뽑은 점을 그대로 쓰므로 Q 를 반영한 점으로 바꾼다
            ref.sigmas_f = ref.points_fn.sigma_points(ref.x, ref.P)
            ref.update(np.array([z]))
    else:
        ref = (RefKF if kind is KalmanFilter else RefEKF)(2, 1, 1)
        ref.F, ref.B = model.F, model.B[:, None]
        std = model.value_std if kind is KalmanFilter else model.measurement_std
        ref.H, ref.R = np.array([[1.0, 0.0]]), np.array([[std**2]])

        def step(u, z):
            ref.predict(u=np.array([u]))
            if kind is KalmanFilter:
                ref.update(np.array([float(model.h_inverse(z))]))
            else:
                ref.update(np.array([z]), lambda x: np.array([[float(model.h_derivative(x[0])), 0.0]]),
                           lambda x: np.atleast_1d(model.h(x[0])))
    ref.Q = model.Q
    return ref, step


@ALL
@pytest.mark.parametrize("kind", KALMAN_FAMILY)
def test_matches_filterpy(scenario, kind):
    model = make_model(scenario)
    data = record(scenario, scenario.defaults(), 0)
    ours = kind(model)
    ours.initialize(data.measurement[0])
    ref, step = reference_step(kind, model)
    ref.x, ref.P = ours.x.copy(), ours.P.copy()
    for u, z in zip(data.rate[1:400], data.measurement[1:400]):
        ours.step(u, z)
        step(u, z)
        np.testing.assert_allclose(ours.x, ref.x, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(ours.P, ref.P, rtol=1e-6, atol=1e-10)
        assert np.linalg.eigvalsh(ours.P).min() > 0


@ALL
def test_all_filters_track_noise_free_signal(scenario):
    result = compare.run(scenario.key, quiet(scenario), 0)
    span = np.ptp(result["truth"])
    for key in compare.ALGORITHMS:
        assert result["results"][key]["max"] < 0.01 * span, key


@ALL
def test_all_filters_improve_on_raw_sensor(scenario):
    """시드 10개 평균에서 모든 필터가 센서값보다 정확하다."""
    raw, filtered = [], []
    for seed in range(10):
        result = compare.run(scenario.key, scenario.defaults(), seed)
        raw.append(result["sensor_metrics"]["rmse"])
        filtered.append([result["results"][k]["rmse"] for k in compare.ALGORITHMS])
        for key in compare.ALGORITHMS:
            assert np.isfinite(result["results"][key]["estimate"]).all()
    assert (np.mean(filtered, axis=0) < np.mean(raw)).all()


@pytest.mark.parametrize("key", ["ultrasonic", "gps"])
def test_kalman_family_is_identical_for_linear_sensors(key):
    result = compare.run(key, SCENARIOS[key].defaults(), 3)["results"]
    for other in ("ekf", "ukf"):
        np.testing.assert_allclose(result[other]["estimate"], result["kalman"]["estimate"], rtol=1e-8)


def test_nonlinear_filters_beat_kf_on_thermistor():
    scenario = SCENARIOS["thermistor"]
    results = [compare.run("thermistor", scenario.defaults(), s)["results"] for s in range(10)]
    mean = {k: np.mean([r[k]["rmse"] for r in results]) for k in compare.ALGORITHMS}
    assert max(mean["ekf"], mean["ukf"], mean["particle"]) < mean["kalman"]


def test_complementary_formula():
    model = make_model(SCENARIOS["gps"])
    f = ComplementaryFilter(model, alpha=0.9)
    f.initialize(10.0)
    f.step(u=5.0, z=20.0)
    assert f.value == pytest.approx(0.9 * (10 + 5 * 0.2) + 0.1 * 20)


def test_particle_matches_kalman_when_model_is_right():
    """선형 가우시안 문제에서는 KF 가 최적이므로 입자가 많으면 KF 와 같아진다."""
    scenario = SCENARIOS["gps"]
    params = quiet(scenario) | {"white": scenario.assumed_measurement_std, "rate_noise": 0.2, "bias": 0.2}
    data = record(scenario, params, 1)
    model = make_model(scenario)
    kf, _ = compare.run_filter(KalmanFilter(model), data)
    pf, _ = compare.run_filter(ParticleFilter(model, 20_000), data)
    assert np.sqrt(np.mean((kf - pf) ** 2)) < 0.1 * np.sqrt(np.mean((kf - data.truth) ** 2)) + 0.02


@pytest.mark.parametrize("robust", [False, True])
def test_particle_weights_and_resampling(robust):
    scenario = SCENARIOS["ultrasonic"]
    data = record(scenario, scenario.defaults(), 0)
    f = ParticleFilter(make_model(scenario), 300, robust)
    f.initialize(data.measurement[0])
    resampled = 0
    for u, z in zip(data.rate[1:], data.measurement[1:]):
        f.step(u, z)
        assert f.weights.sum() == pytest.approx(1)
        assert 1 <= f.effective_sample_size() <= 300 + 1e-6
        resampled += np.ptp(f.weights) == 0
    assert resampled > 0


def test_robust_particle_filter_resists_outliers():
    scenario = SCENARIOS["ultrasonic"]
    params = scenario.defaults() | {"robust": 1.0}
    results = [compare.run("ultrasonic", params, s)["results"] for s in range(10)]
    assert np.mean([r["particle"]["rmse"] for r in results]) < 0.5 * np.mean([r["kalman"]["rmse"] for r in results])


@ALL
def test_extreme_sliders_stay_finite(scenario):
    params = {c.key: c.maximum for c in scenario.controls} | {"particles": 50}
    for robust in (0.0, 1.0):
        result = compare.run(scenario.key, params | {"robust": robust}, 0)
        for key in compare.ALGORITHMS:
            assert np.isfinite(result["results"][key]["estimate"]).all(), key


def test_run_is_reproducible():
    first, second = (compare.run("tilt", SCENARIOS["tilt"].defaults(), 5) for _ in range(2))
    for key in compare.ALGORITHMS:
        np.testing.assert_array_equal(first["results"][key]["estimate"], second["results"][key]["estimate"])
