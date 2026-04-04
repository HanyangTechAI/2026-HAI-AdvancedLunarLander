# User Guide

이 문서는 코드를 수정하지 않고도 시뮬레이터를 실행하고, 플레이하고, 수치를 조정하고 싶은 사람을 위한 안내서입니다.

## 이 시스템으로 할 수 있는 것

- 미니 태양계에서 우주선을 직접 조작할 수 있습니다.
- 헤드리스 시뮬레이션으로 반복 실험을 할 수 있습니다.
- 강화학습 환경으로 상태와 보상을 받을 수 있습니다.
- 행성 반지름, 중력 파라미터, 궤도 반지름, 우주선 추력 같은 값을 실시간으로 바꿔볼 수 있습니다.
- 태양이 있는 버전, 태양이 없는 버전, 행성 하나만 있는 버전을 설정 파일로 바꿔가며 실행할 수 있습니다.

## 설치

```bash
uv sync
```

## 실행 방법

플레이어블 샌드박스:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml
```

`Q/E` 조작 스킴:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml --control-scheme qe
```

`J/L` 조작 스킴:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml --control-scheme jl
```

태양 없는 버전:

```bash
uv run -m advanced_lunar_lander play --config configs/sunless_orbits.toml
```

행성 하나만 있는 버전:

```bash
uv run -m advanced_lunar_lander play --config configs/single_planet_only.toml
```

종료 조건을 대부분 끈 실험실 모드:

```bash
uv run -m advanced_lunar_lander play --config configs/lab_solar_system.toml
```

헤드리스 시뮬레이션:

```bash
uv run -m advanced_lunar_lander simulate --steps 300 --action "0.8,0.0,0.0,0.0"
```

Gym 환경 점검:

```bash
uv run -m advanced_lunar_lander env-demo --steps 120
```

## 게임 조작

- 화면은 전체 태양계 메인 뷰와 우주선 확대 추적 뷰를 동시에 보여줍니다.
- 실행할 때 `--control-scheme qe` 또는 `--control-scheme jl`로 조작 스킴을 고를 수 있습니다.
- `QE` 스킴은 `WASDQE`만 입력으로 쓰고, `JL` 스킴은 `WASDJL`만 입력으로 씁니다.
- `W/S`: 메인 추력
- `A/D`: 질량 중심을 지나는 좌우 추력
- `J/L`: 회전 효과가 섞이는 좌우 추력
- `Q/E`: 기본은 상수 각속도 회전, 패널에서 토크 모드로 변경 가능
- `R`: 리셋
- `P`: 일시정지
- `1/2/3`: 카메라 전환
- `Z/X`: 줌 인/줌 아웃
- `T`: 튜닝 패널 열기/닫기
- `위/아래`: 튜닝 파라미터 선택
- `위/아래 길게 누르기`: 선택 이동이 천천히 가속되며 연속 이동
- `좌/우`: 현재 파라미터의 가장 작은 유효 자리부터 조정
- `좌/우 길게 누르기`: 값이 점점 빨라지며 연속 조정되고, 키를 떼는 순간 한 번 적용
- `Shift + 좌/우`: 더 큰 폭으로 더 빠르게 조정
- `F5`: 파일에서 다시 불러오기
- `F6`: 현재 튜닝 값을 파일로 저장
- 한글 입력기가 켜져 있어도 물리 키 위치 기준으로 같은 조작이 들어갑니다.

## 어떤 파일을 수정하면 되는가

일반 사용자가 가장 자주 손대는 파일은 [`configs/default_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/default_solar_system.toml)입니다.
태양 없는 실험은 [`configs/sunless_orbits.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/sunless_orbits.toml), 단일 행성 실험은 [`configs/single_planet_only.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/single_planet_only.toml), 종료 없는 실험실은 [`configs/lab_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/lab_solar_system.toml)을 시작점으로 쓰면 됩니다.

여기서 바꿀 수 있는 대표 값:

- 태양 중력 파라미터와 반지름
- 각 행성의 반지름, 중력 파라미터, 공전 반지름, 공전 주기, 착륙 허용 속도
- 각 행성의 이름과 색상
- 각 행성의 `phase`를 비워두면 reset 때마다 시작 각도가 랜덤으로 바뀜
- 우주선 질량, 연료량, 추력, 회전 토크
- 몸체 체력, 충돌 종료 규칙
- `Q/E`의 회전 입력 방식을 `상수 각속도`와 `토크` 중에서 선택
  단, 이 항목은 `--control-scheme qe`로 실행했을 때만 실제 조작에 사용됩니다.
- 시간 간격과 월드 경계

## 튜닝 팁

- 특정 천체가 너무 강하게 끌어당긴다면 그 천체의 `gravity_parameter`를 낮춰보세요.
- 출발이 너무 무겁다면 `ship.main_thruster_force`를 올리세요.
- 회전 제어가 답답하면 `ship.angular_thruster_torque`를 올리세요.
- `Q/E`를 직접 회전키처럼 쓰고 싶으면 `--control-scheme qe`로 실행한 뒤 `QE 회전 입력 방식`을 `상수 각속도`로 둡니다.
- `Q/E`도 물리 토크처럼 시험하고 싶으면 `--control-scheme qe`로 실행한 뒤 `QE 회전 입력 방식`을 `토크`로 바꿉니다.
- `J/L` 스킴을 쓰고 싶으면 `--control-scheme jl`로 실행합니다. 이때는 `Q/E` 입력이 비활성화됩니다.
- 공전 변화가 너무 빠르면 `orbit_period`를 키우세요.
- 매번 다른 시작 배치를 보고 싶으면 패널의 `행성 위치 랜덤 시작`을 켜거나 `phase`를 비워두세요.
- 실험 중 계속 이어서 보고 싶으면 패널에서 각 종료 조건을 꺼두세요.
- 타깃 착륙 판정을 쉽게 하려면 `safe_landing_speed`와 `safe_landing_tilt`를 완화하세요.

## 결과를 보는 방법

- 게임 화면에서는 HUD에서 속도, 연료, 회전 방향, 다리 접촉 여부, 타깃까지 거리 등을 확인할 수 있습니다.
- `simulate` 명령은 최종 상태를 출력합니다.
- `simulate --trace-out trace.csv`를 사용하면 시간별 로그를 CSV로 저장할 수 있습니다.

## 자주 있는 질문

`왜 바로 추락하나요?`
초기 자세, 초기 고도, 천체별 중력 파라미터, 메인 추력의 조합이 맞지 않을 가능성이 큽니다.

`왜 태양에 못 착륙하나요?`
현재 기본 설계에서는 태양은 착륙 대상이 아니라 중심 중력원입니다.

`왜 목표가 아닌 다른 행성에 착륙했는데 성공이 아니죠?`
미션 설정에서 지정한 `target_planet`에 착륙해야 성공입니다.

`계속 실험하고 싶은데 자꾸 끝나요`
[`configs/lab_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/lab_solar_system.toml)으로 실행하면 시간 제한, 충돌 종료, 착륙 종료를 꺼둔 실험실 모드를 쓸 수 있습니다.
