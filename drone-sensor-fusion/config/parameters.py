"""프로젝트 전체 파라미터.

기본 노이즈 값은 실측값이 아니라 소비자급 MEMS IMU 를 염두에 둔 설계 가정이다.
`_deg` 가 붙은 필드만 도 단위이고, 계산에는 같은 이름의 `_rad` 속성을 사용한다.
좌표계와 부호 규약은 docs/DESIGN.md 2절을 따른다.
"""

from dataclasses import dataclass, field
from math import radians

GRAVITY = 9.80665  # m/s^2


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class SimulationConfig:
    dt: float = 0.01  # s
    duration: float = 60.0  # s
    max_pitch_deg: float = 60.0
    drag_time_constant: float = 0.5  # s, 'flight' 모드에서만 사용
    translation_mode: str = "quasi_static"  # 'quasi_static' | 'flight'

    def __post_init__(self) -> None:
        _require(0 < self.dt < self.duration, "0 < dt < duration 이어야 합니다")
        _require(0 < self.max_pitch_deg < 90, "max_pitch_deg 는 0~90 사이여야 합니다")
        _require(self.drag_time_constant > 0, "drag_time_constant 는 양수여야 합니다")
        _require(self.translation_mode in ("quasi_static", "flight"),
                 f"알 수 없는 translation_mode: {self.translation_mode}")

    @property
    def n_samples(self) -> int:
        """t = 0 을 포함한 샘플 수."""
        return round(self.duration / self.dt) + 1


@dataclass(frozen=True)
class MotionConfig:
    """자세 궤적. 각도는 deg, 주파수는 Hz."""

    kind: str = "sinusoidal"  # 'hover' | 'sinusoidal' | 'rapid'
    yaw_rate_deg: float = 0.0  # deg/s, 일정한 yaw 회전

    # (진폭, 주파수, 위상 deg) 사인파의 합
    roll_sines: tuple[tuple[float, float, float], ...] = ((20.0, 0.10, 0.0), (6.0, 0.43, 0.0))
    pitch_sines: tuple[tuple[float, float, float], ...] = ((15.0, 0.07, 0.0), (5.0, 0.31, 0.0))

    # 목표 각도를 순서대로 반복한다. 매 rapid_interval_s 마다 다음 목표로 이동한다.
    rapid_roll_deg: tuple[float, ...] = (0.0, 40.0, -40.0, 0.0, 30.0, 0.0)
    rapid_pitch_deg: tuple[float, ...] = (0.0, 0.0, 30.0, -30.0, 30.0, 0.0)
    rapid_interval_s: float = 3.0
    rapid_transition_s: float = 0.4

    def __post_init__(self) -> None:
        _require(self.kind in ("hover", "sinusoidal", "rapid"), f"알 수 없는 운동: {self.kind}")
        _require(0 < self.rapid_transition_s <= self.rapid_interval_s,
                 "0 < rapid_transition_s <= rapid_interval_s 이어야 합니다")
        _require(len(self.rapid_roll_deg) == len(self.rapid_pitch_deg) >= 1,
                 "rapid_roll_deg 와 rapid_pitch_deg 의 길이가 같아야 합니다")


@dataclass(frozen=True)
class ImuConfig:
    """시뮬레이션의 실제 센서 특성. 필터에는 전달하지 않는다."""

    gyro_noise_std_deg: float = 0.3  # deg/s, 샘플별
    gyro_bias_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)  # deg/s
    gyro_bias_rate_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)  # deg/s^2
    gyro_bias_walk_deg: float = 0.0  # deg/s/sqrt(s), x·y 축에만 적용
    accel_noise_std: float = 0.2  # m/s^2, 샘플별
    vibration_amplitude: float = 0.0  # m/s^2, 주파수 성분마다의 진폭
    vibration_frequencies_hz: tuple[float, ...] = (17.0, 31.0)

    # 비가우시안 노이즈 (실험 E)
    noise_shape: str = "gaussian"  # 'gaussian' | 'skewed', 평균 0 과 표준편차는 같다
    gyro_outlier_probability: float = 0.0  # 축·샘플별 발생 확률
    gyro_outlier_std_deg: float = 20.0  # deg/s, 발생 시 더해지는 값의 표준편차
    accel_outlier_probability: float = 0.0
    accel_outlier_std: float = 10.0  # m/s^2

    def __post_init__(self) -> None:
        _require(min(self.gyro_noise_std_deg, self.gyro_bias_walk_deg,
                     self.accel_noise_std, self.vibration_amplitude,
                     self.gyro_outlier_std_deg, self.accel_outlier_std) >= 0,
                 "노이즈 크기는 음수일 수 없습니다")
        _require(self.noise_shape in ("gaussian", "skewed"),
                 f"알 수 없는 noise_shape: {self.noise_shape}")
        _require(all(0 <= p <= 1 for p in (self.gyro_outlier_probability,
                                           self.accel_outlier_probability)),
                 "이상치 확률은 0~1 이어야 합니다")

    @property
    def gyro_noise_std_rad(self) -> float:
        return radians(self.gyro_noise_std_deg)

    @property
    def gyro_bias_rad(self) -> tuple[float, ...]:
        return tuple(radians(v) for v in self.gyro_bias_deg)

    @property
    def gyro_bias_rate_rad(self) -> tuple[float, ...]:
        return tuple(radians(v) for v in self.gyro_bias_rate_deg)

    @property
    def gyro_bias_walk_rad(self) -> float:
        return radians(self.gyro_bias_walk_deg)

    @property
    def gyro_outlier_std_rad(self) -> float:
        return radians(self.gyro_outlier_std_deg)


@dataclass(frozen=True)
class FilterConfig:
    """필터가 가정하는 노이즈와 튜닝 값. 모든 실험에서 고정한다."""

    gyro_noise_std_deg: float = 0.3  # deg/s
    gyro_bias_walk_deg: float = 0.02  # deg/s/sqrt(s)
    accel_noise_std: float = 0.2  # m/s^2
    initial_angle_std_deg: float = 2.0
    initial_bias_std_deg: float = 2.0  # deg/s

    complementary_alpha: float = 0.98
    ukf_alpha: float = 1.0
    ukf_beta: float = 2.0
    ukf_kappa: float = 0.0
    pf_particles: int = 1000
    pf_resample_ratio: float = 0.5  # ESS / N 이 이 값보다 작으면 재표본화

    def __post_init__(self) -> None:
        _require(min(self.gyro_noise_std_deg, self.gyro_bias_walk_deg, self.accel_noise_std,
                     self.initial_angle_std_deg, self.initial_bias_std_deg) > 0,
                 "필터의 노이즈 가정은 양수여야 합니다")
        _require(0 <= self.complementary_alpha <= 1, "complementary_alpha 는 0~1 이어야 합니다")
        _require(self.pf_particles >= 2, "pf_particles 는 2 이상이어야 합니다")
        _require(0 <= self.pf_resample_ratio <= 1, "pf_resample_ratio 는 0~1 이어야 합니다")

    @property
    def gyro_noise_std_rad(self) -> float:
        return radians(self.gyro_noise_std_deg)

    @property
    def gyro_bias_walk_rad(self) -> float:
        return radians(self.gyro_bias_walk_deg)

    @property
    def initial_angle_std_rad(self) -> float:
        return radians(self.initial_angle_std_deg)

    @property
    def initial_bias_std_rad(self) -> float:
        return radians(self.initial_bias_std_deg)


@dataclass(frozen=True)
class BenchmarkConfig:
    n_runs: int = 30
    evaluation_seed_start: int = 1000
    tuning_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    eval_start_s: float = 5.0

    def __post_init__(self) -> None:
        _require(self.n_runs >= 1, "n_runs 는 1 이상이어야 합니다")
        _require(self.eval_start_s >= 0, "eval_start_s 는 음수일 수 없습니다")
        _require(not set(self.tuning_seeds) & set(self.evaluation_seeds),
                 "튜닝 시드와 평가 시드는 겹칠 수 없습니다")

    @property
    def evaluation_seeds(self) -> tuple[int, ...]:
        return tuple(range(self.evaluation_seed_start, self.evaluation_seed_start + self.n_runs))


@dataclass(frozen=True)
class ProjectConfig:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    def __post_init__(self) -> None:
        _require(self.benchmark.eval_start_s < self.simulation.duration,
                 "eval_start_s 는 duration 보다 작아야 합니다")
