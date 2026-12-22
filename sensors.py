"""센서별 노이즈 발생 상황과 측정값 생성.

모든 상황은 센서 두 개로 이루어진다.
  측정 센서: z = h(x) + 노이즈      값을 직접 재지만 노이즈가 크다.
  변화율 센서: u = dx/dt + 바이어스 + 노이즈      매끄럽지만 적분하면 오차가 쌓인다.
기본 노이즈 크기는 실측값이 아니라 상황을 보여주기 위해 정한 값이다.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

GRAVITY = 9.80665
STREAMS = ("white", "periodic", "outlier", "correlated", "rate")  # 새 항목은 끝에 추가한다


@dataclass(frozen=True)
class Control:
    """화면의 슬라이더 하나."""

    key: str
    label: str
    unit: str
    minimum: float
    maximum: float
    step: float
    default: float
    group: str  # 'measurement' | 'rate' | 'filter'
    hint: str = ""


@dataclass(frozen=True)
class Scenario:
    key: str
    name: str
    situation: str
    noise_story: str
    value_label: str
    value_unit: str
    measurement_label: str
    measurement_unit: str
    rate_label: str
    dt: float
    duration: float
    truth: Callable  # t -> x
    truth_rate: Callable  # t -> dx/dt
    h: Callable  # x -> z
    h_inverse: Callable  # z -> x
    h_derivative: Callable  # x -> dz/dx
    nominal: float  # 선형 필터가 측정 노이즈를 환산하는 기준점
    assumed_measurement_std: float
    assumed_rate_std: float
    assumed_bias_std: float
    assumed_bias_walk: float
    periodic_frequency: float  # Hz
    correlation_time: float  # s
    outliers_positive_only: bool
    controls: tuple[Control, ...] = field(default=())

    @property
    def time(self) -> np.ndarray:
        return np.arange(round(self.duration / self.dt) + 1) * self.dt

    def defaults(self) -> dict[str, float]:
        return {control.key: control.default for control in self.controls}


@dataclass(frozen=True)
class Recording:
    time: np.ndarray
    truth: np.ndarray
    measurement: np.ndarray  # 측정 센서의 원래 단위
    noise: np.ndarray  # measurement - h(truth)
    rate: np.ndarray


def _controls(unit, rate_unit, *, white, periodic, periodic_label, outlier_rate, outlier_size,
              correlated, rate_noise, bias, drift, alpha):
    """(기본값, 최댓값) 쌍으로 슬라이더 목록을 만든다."""
    def control(key, label, unit_, pair, group, hint=""):
        default, maximum = pair
        step = 10.0 ** np.floor(np.log10(maximum / 50))
        return Control(key, label, unit_, 0.0, maximum, float(step), default, group, hint)

    return (
        control("white", "백색 노이즈", unit, white, "measurement", "매 샘플 무작위로 생기는 잡음의 표준편차"),
        control("periodic", periodic_label, unit, periodic, "measurement", "일정한 주파수로 흔들리는 잡음의 진폭"),
        control("outlier_rate", "이상치 빈도", "%", outlier_rate, "measurement", "갑자기 튀는 값이 나올 확률"),
        control("outlier_size", "이상치 크기", unit, outlier_size, "measurement", "튀는 값의 표준편차"),
        control("correlated", "느린 떠돌이 오차", unit, correlated, "measurement", "천천히 변해 평균으로 지워지지 않는 오차"),
        Control("skew", "비대칭 정도", "", 0.0, 1.0, 0.05, 0.0, "measurement",
                "백색 노이즈가 한쪽으로 치우치는 정도. 평균과 크기는 그대로다"),
        control("rate_noise", "노이즈", rate_unit, rate_noise, "rate"),
        control("bias", "바이어스", rate_unit, bias, "rate", "항상 더해지는 일정한 오차"),
        control("drift", "드리프트", f"{rate_unit}/분", drift, "rate", "바이어스가 1분 동안 변하는 양"),
        Control("alpha", "상보 필터 α", "", 0.5, 0.999, 0.001, alpha, "filter",
                "클수록 변화율 센서를 더 믿는다"),
        Control("noise_scale", "가정한 측정 노이즈 배율", "배", 0.1, 30.0, 0.1, 1.0, "filter",
                "KF, EKF, UKF, PF가 믿는 측정 노이즈의 크기. 클수록 측정값을 덜 믿는다"),
        Control("particles", "입자 수", "개", 50, 2000, 50, 500, "filter", "Particle Filter가 쓰는 입자의 수"),
        Control("robust", "PF 이상치 대비", "", 0, 1, 1, 0, "filter",
                "켜면 Particle Filter의 우도를 꼬리가 두꺼운 Student-t 분포로 바꾼다"),
    )


def _sines(offset, *components):
    """(진폭, 주기 s, 위상 rad) 사인파의 합과 그 도함수."""
    def value(t):
        return offset + sum(a * np.sin(2 * np.pi * t / p + ph) for a, p, ph in components)

    def rate(t):
        return sum(a * 2 * np.pi / p * np.cos(2 * np.pi * t / p + ph) for a, p, ph in components)

    return value, rate


def _tilt() -> Scenario:
    truth, rate = _sines(0.0, (35.0, 10.0, 0.0), (10.0, 2.7, 0.0))
    return Scenario(
        key="tilt", name="기울기 센서", dt=0.01, duration=20.0,
        situation="모터 옆에 달린 장비가 좌우로 기울어진다",
        noise_story="가속도계는 모터 진동에 흔들리고, 자이로는 조금씩 한쪽으로 밀린다.",
        value_label="기울기", value_unit="°", measurement_label="가속도계", measurement_unit="m/s²",
        rate_label="자이로", truth=truth, truth_rate=rate,
        h=lambda x: GRAVITY * np.sin(np.radians(x)),
        h_inverse=lambda z: np.degrees(np.arcsin(np.clip(z / GRAVITY, -1, 1))),
        h_derivative=lambda x: GRAVITY * np.cos(np.radians(x)) * np.pi / 180,
        nominal=0.0, assumed_measurement_std=0.8, assumed_rate_std=0.5, assumed_bias_std=2.0,
        assumed_bias_walk=0.05, periodic_frequency=17.0, correlation_time=2.0,
        outliers_positive_only=False,
        controls=_controls("m/s²", "°/s", white=(0.5, 3), periodic=(1.0, 5), periodic_label="모터 진동",
                           outlier_rate=(0, 20), outlier_size=(5, 20), correlated=(0, 3),
                           rate_noise=(0.5, 10), bias=(1.5, 10), drift=(0, 20), alpha=0.98))


def _ultrasonic() -> Scenario:
    truth, rate = _sines(160.0, (100.0, 30.0, 0.0), (25.0, 11.0, 0.0))
    cm_per_ms = 34.3 / 2  # 음속 343 m/s, 왕복
    return Scenario(
        key="ultrasonic", name="초음파 거리 센서", dt=0.05, duration=60.0,
        situation="로봇이 벽 앞에서 다가갔다 멀어진다",
        noise_story="초음파가 다른 물체를 거쳐 돌아오면 실제보다 훨씬 먼 거리로 튄다.",
        value_label="거리", value_unit="cm", measurement_label="반사 시간", measurement_unit="ms",
        rate_label="바퀴 속도계", truth=truth, truth_rate=rate,
        h=lambda x: x / cm_per_ms, h_inverse=lambda z: z * cm_per_ms,
        h_derivative=lambda x: np.ones_like(x, dtype=float) / cm_per_ms,
        nominal=160.0, assumed_measurement_std=0.2, assumed_rate_std=2.0, assumed_bias_std=5.0,
        assumed_bias_walk=0.1, periodic_frequency=3.0, correlation_time=3.0,
        outliers_positive_only=True,
        controls=_controls("ms", "cm/s", white=(0.2, 1.5), periodic=(0, 2), periodic_label="주기적 간섭",
                           outlier_rate=(6, 30), outlier_size=(5, 15), correlated=(0, 2),
                           rate_noise=(2, 30), bias=(3, 20), drift=(0, 20), alpha=0.95))


def _gps() -> Scenario:
    truth, rate = _sines(50.0, (35.0, 100.0, 0.0), (8.0, 37.0, 0.0))
    return Scenario(
        key="gps", name="GPS 위치 센서", dt=0.2, duration=200.0,
        situation="배송 로봇이 높은 건물 사이 골목을 오간다",
        noise_story="건물에 반사된 신호 때문에 위치가 몇 초에 걸쳐 천천히 떠다닌다.",
        value_label="위치", value_unit="m", measurement_label="GPS", measurement_unit="m",
        rate_label="바퀴 속도계", truth=truth, truth_rate=rate,
        h=lambda x: np.asarray(x, dtype=float), h_inverse=lambda z: np.asarray(z, dtype=float),
        h_derivative=lambda x: np.ones_like(x, dtype=float),
        nominal=50.0, assumed_measurement_std=2.5, assumed_rate_std=0.2, assumed_bias_std=0.3,
        assumed_bias_walk=0.005, periodic_frequency=0.5, correlation_time=10.0,
        outliers_positive_only=False,
        controls=_controls("m", "m/s", white=(2, 10), periodic=(0, 8), periodic_label="주기적 간섭",
                           outlier_rate=(1, 20), outlier_size=(15, 40), correlated=(3, 12),
                           rate_noise=(0.2, 3), bias=(0.2, 2), drift=(0, 1), alpha=0.97))


def thermistor(swing: float = 52.0) -> Scenario:
    """swing: 85 °C 를 중심으로 온도가 오르내리는 폭. 클수록 센서의 휘어진 특성이 드러난다."""
    truth, rate = _sines(85.0, (swing, 60.0, -np.pi / 2), (swing / 13, 13.0, 0.0))
    supply, beta, reference = 3.3, 3950.0, 298.15  # V, K, 25 °C. 분압 저항은 25 °C 저항과 같다

    def ratio(x):
        return np.exp(beta * (1 / (np.asarray(x, dtype=float) + 273.15) - 1 / reference))

    def h(x):
        return supply * ratio(x) / (1 + ratio(x))

    low, high = float(h(200.0)), float(h(-20.0))  # 센서의 사용 온도 범위

    def h_inverse(z):
        z = np.clip(z, low, high)
        return 1 / (1 / reference + np.log(z / (supply - z)) / beta) - 273.15

    return Scenario(
        key="thermistor", name="온도 센서", dt=0.04, duration=60.0,
        situation="3D 프린터 노즐이 가열됐다 식는다",
        noise_story="전원 잡음이 섞인다. 뜨거울수록 전압 변화가 작아져 같은 잡음도 큰 온도 오차가 된다.",
        value_label="온도", value_unit="°C", measurement_label="서미스터 전압", measurement_unit="V",
        rate_label="히터 전력으로 계산한 온도 변화율", truth=truth, truth_rate=rate, h=h, h_inverse=h_inverse,
        h_derivative=lambda x: -h(x) / (1 + ratio(x)) * beta / (np.asarray(x) + 273.15) ** 2,
        nominal=85.0, assumed_measurement_std=0.015, assumed_rate_std=0.3, assumed_bias_std=1.0,
        assumed_bias_walk=0.02, periodic_frequency=60.0, correlation_time=5.0,
        outliers_positive_only=False,
        controls=_controls("V", "°C/s", white=(0.01, 0.1), periodic=(0.01, 0.1), periodic_label="60 Hz 전원 잡음",
                           outlier_rate=(0, 20), outlier_size=(0.2, 1), correlated=(0, 0.05),
                           rate_noise=(0.3, 5), bias=(0.5, 5), drift=(0, 5), alpha=0.98))


SCENARIOS = {scenario.key: scenario for scenario in (_tilt(), _ultrasonic(), _gps(), thermistor())}


def _stream(seed: int, name: str) -> np.random.Generator:
    """노이즈 종류마다 독립된 난수열. 하나를 바꿔도 나머지 잡음은 그대로다."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(STREAMS.index(name),)))


def _white(rng, size, std, skew):
    """평균 0, 표준편차 std. skew 가 1 이면 지수분포, 0 이면 가우시안이다."""
    gaussian, exponential = rng.standard_normal(size), rng.exponential(size=size) - 1
    return std * (np.sqrt(1 - skew**2) * gaussian + skew * exponential)


def _correlated(rng, size, std, decay):
    """1차 Gauss-Markov 과정. 분산은 시간에 따라 변하지 않는다."""
    drive = rng.standard_normal(size)
    result = np.empty(size)
    result[0] = drive[0]
    for k in range(1, size):
        result[k] = decay * result[k - 1] + np.sqrt(1 - decay**2) * drive[k]
    return std * result


def record(scenario: Scenario, params: dict[str, float], seed: int) -> Recording:
    time = scenario.time
    truth = scenario.truth(time)
    n = time.size

    noise = _white(_stream(seed, "white"), n, params["white"], params["skew"])
    phase = _stream(seed, "periodic").uniform(0, 2 * np.pi)
    noise += params["periodic"] * np.sin(2 * np.pi * scenario.periodic_frequency * time + phase)
    rng = _stream(seed, "outlier")
    hit = rng.random(n) < params["outlier_rate"] / 100
    jump = params["outlier_size"] * rng.standard_normal(n)
    noise += hit * (np.abs(jump) if scenario.outliers_positive_only else jump)
    noise += _correlated(_stream(seed, "correlated"), n, params["correlated"],
                         np.exp(-scenario.dt / scenario.correlation_time))

    rate = (scenario.truth_rate(time) + params["bias"] + params["drift"] * time / 60
            + params["rate_noise"] * _stream(seed, "rate").standard_normal(n))
    return Recording(time, truth, scenario.h(truth) + noise, noise, rate)
