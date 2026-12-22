"""센서 상황과 노이즈 생성 검증."""

import numpy as np
import pytest

from sensors import SCENARIOS, _correlated, _white, record

ALL = pytest.mark.parametrize("scenario", SCENARIOS.values(), ids=SCENARIOS)


def quiet(scenario):
    return {c.key: c.default if c.group == "filter" else 0.0 for c in scenario.controls}


@ALL
def test_measurement_function_and_inverse(scenario):
    x = scenario.truth(scenario.time)
    np.testing.assert_allclose(scenario.h_inverse(scenario.h(x)), x, atol=1e-8)
    step = 1e-4
    numeric = (scenario.h(x + step) - scenario.h(x - step)) / (2 * step)
    np.testing.assert_allclose(scenario.h_derivative(x), numeric, rtol=1e-5)


@ALL
def test_truth_rate_is_derivative(scenario):
    t, step = scenario.time, 1e-5
    numeric = (scenario.truth(t + step) - scenario.truth(t - step)) / (2 * step)
    np.testing.assert_allclose(scenario.truth_rate(t), numeric, atol=1e-5)


@ALL
def test_defaults_are_within_slider_range(scenario):
    for control in scenario.controls:
        assert control.minimum <= control.default <= control.maximum


@ALL
def test_no_noise_gives_ideal_sensors(scenario):
    data = record(scenario, quiet(scenario), seed=0)
    np.testing.assert_array_equal(data.noise, 0)
    np.testing.assert_allclose(scenario.h_inverse(data.measurement), data.truth, atol=1e-8)
    np.testing.assert_allclose(data.rate, scenario.truth_rate(data.time))


@ALL
def test_seed_and_noise_independence(scenario):
    params = scenario.defaults()
    first, same, other = (record(scenario, params, s) for s in (1, 1, 2))
    np.testing.assert_array_equal(first.measurement, same.measurement)
    assert not np.array_equal(first.measurement, other.measurement)
    changed = record(scenario, params | {"white": params["white"] * 2}, 1)
    np.testing.assert_array_equal(first.rate, changed.rate)


@pytest.mark.parametrize("skew", [0.0, 0.5, 1.0])
def test_white_noise_keeps_mean_and_size(skew):
    x = _white(np.random.default_rng(0), 400_000, 2.0, skew)
    assert x.mean() == pytest.approx(0, abs=0.02)
    assert x.std() == pytest.approx(2, rel=0.02)
    assert np.mean((x / 2) ** 3) == pytest.approx(2 * skew**3, abs=0.1)


def test_correlated_noise():
    x = _correlated(np.random.default_rng(0), 400_000, 3.0, 0.9)
    assert x.std() == pytest.approx(3, rel=0.03)
    assert np.corrcoef(x[1:], x[:-1])[0, 1] == pytest.approx(0.9, abs=0.01)


def test_outliers_and_bias():
    scenario = SCENARIOS["ultrasonic"]
    params = quiet(scenario) | {"outlier_rate": 20, "outlier_size": 5, "bias": 3, "drift": 6}
    data = record(scenario, params, 0)
    assert (data.noise >= 0).all()  # 초음파는 항상 더 멀리 튄다
    assert (data.noise > 0).mean() == pytest.approx(0.2, abs=0.04)
    error = data.rate - scenario.truth_rate(data.time)
    np.testing.assert_allclose(error[[0, -1]], [3, 9])


def test_mains_hum_is_visible_after_sampling():
    """60 Hz 잡음이 샘플링 주파수의 배수에 걸려 상수로 변하지 않아야 한다."""
    scenario = SCENARIOS["thermistor"]
    noise = record(scenario, quiet(scenario) | {"periodic": 0.05}, 0).noise
    assert noise.std() == pytest.approx(0.05 / np.sqrt(2), rel=0.05)


@ALL
def test_defaults_lie_on_slider_steps(scenario):
    """기본값이 슬라이더 간격에 맞지 않으면 화면의 값과 계산에 쓴 값이 어긋난다."""
    for control in scenario.controls:
        steps = (control.default - control.minimum) / control.step
        assert steps == pytest.approx(round(steps), abs=1e-6), control.key
