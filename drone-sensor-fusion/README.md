# Drone Sensor Fusion Benchmark

드론의 Roll/Pitch 추정에 쓰이는 다섯 가지 센서 융합 알고리즘(Complementary, KF, EKF, UKF, Particle)을
같은 센서 데이터로 비교한다. 목표는 우열을 정하는 것이 아니라 센서 환경과 운동 특성에 따라
성능이 어떻게 달라지는지 밝히는 것이다.

좌표계, 운동 방정식, 측정 방정식은 [설계 문서](docs/DESIGN.md)에 있다.

## 설치와 실행 (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
.venv\Scripts\python -m pytest
.venv\Scripts\python -m evaluation.sensor_validation
.venv\Scripts\python -m evaluation.parameter_sweep
```

- `sensor_validation`: 센서 데이터를 이론값과 비교한다.
- `parameter_sweep`: 튜닝용 시드로 필터 파라미터의 영향을 측정한다. 뒤에 `kalman`처럼 이름을 붙이면 그 필터만 실행한다.

그래프와 CSV는 `results/` 아래 같은 이름의 폴더에 저장된다.

## 진행 상황

- [x] 1. 프로젝트 구조 및 개발 환경
- [x] 2. 드론 운동 모델
- [x] 3. IMU 센서 시뮬레이터
- [x] 4. 센서 데이터 검증 및 시각화
- [x] 5. Complementary Filter
- [x] 6. KF
- [x] 7. EKF
- [ ] 8. UKF
- [ ] 9. PF
- [ ] 10. 알고리즘 단위 테스트
- [ ] 11. 실험 자동화
- [ ] 12. 평가 지표 및 그래프
- [ ] 13. README 및 기술 문서

실험 A~E의 결과는 아직 없다.
