# 2026-HAI-Project6jo

이 저장소는 프로젝트 전체를 담는 메인 디렉터리이며, 현재는 그 안의 핵심 하위 시스템 중 하나인 `Advanced Lunar Lander` 시뮬레이션 스택이 구현되어 있습니다.

루트 `README.md`는 프로젝트 메인 안내서 역할을 유지합니다.  
시뮬레이터의 상세 설계, 개발 흐름, 물리 모델, 상태 정의, 파일 맵은 [`docs/README.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/README.md)와 각 폴더의 `README.md`에 분리해 두었습니다.

## 이 저장소에 지금 들어 있는 것

현재 구현된 하위 시스템은 다음 세 가지를 같은 물리 코어 위에서 공유합니다.

- `gymnasium` custom environment
- 사람이 직접 조작할 수 있는 `pygame` 기반 샌드박스 게임
- 설정값을 조정하며 반복 실험할 수 있는 헤드리스 시뮬레이터

이 하위 시스템의 목표는 다음과 같습니다.

- 기본값으로는 태양 1개와 행성 4개를 운영하고, 시나리오에 따라 태양 제거나 행성 수 변경이 가능
- 우주선이 행성에서 출발하고, 행성 간 이동을 거쳐, 목표 행성에 착륙
- 연속형 액션 공간 사용
- 시뮬레이터, 게임, 강화학습 환경이 같은 설정과 같은 물리엔진을 사용
- 수업/프로젝트 진행 중 행성 및 우주선 파라미터를 빠르게 튜닝 가능

## 처음 보는 사람을 위한 읽기 순서

1. 이 문서를 먼저 읽어 저장소 전체 그림을 이해합니다.
2. 값만 빠르게 조정해보려면 [`docs/tuning-quickstart.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/tuning-quickstart.md)를 봅니다.
3. [`docs/user-guide.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/user-guide.md)에서 실행법과 조작법을 봅니다.
4. [`docs/architecture.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/architecture.md)에서 시스템 흐름을 이해합니다.
5. [`docs/file-map.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/file-map.md)에서 파일별 역할을 확인합니다.
6. 강화학습 관점이 필요하면 [`docs/observation-and-action-spec.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/observation-and-action-spec.md)를 읽습니다.

## 빠른 시작

`uv`로 환경 동기화:

```bash
uv sync
```

플레이어블 샌드박스 실행:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml
```

`Q/E` 회전 스킴으로 실행:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml --control-scheme qe
```

`J/L` 오프셋 회전 스킴으로 실행:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml --control-scheme jl
```

종료 조건을 거의 끈 실험실 샌드박스 실행:

```bash
uv run -m advanced_lunar_lander play --config configs/lab_solar_system.toml
```

헤드리스 시뮬레이션 실행:

```bash
uv run -m advanced_lunar_lander simulate \
  --config configs/default_solar_system.toml \
  --steps 600 \
  --action "1.0,0.0,0.0,0.0"
```

Gymnasium 환경 스모크 테스트:

```bash
uv run -m advanced_lunar_lander env-demo --steps 120
```

테스트 실행:

```bash
uv run pytest
```

## 저장소 구조

- [`configs/`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs)
  시뮬레이터 파라미터가 들어 있는 시나리오 파일들입니다.
- [`docs/`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs)
  사용자 문서, 개발 문서, 아키텍처 설명, 파일 맵이 들어 있습니다.
- [`src/`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src)
  실제 파이썬 패키지 소스 코드가 들어 있습니다.
- [`tests/`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/tests)
  기본 회귀 테스트와 스모크 테스트가 들어 있습니다.

## 시뮬레이터 하위 시스템 한눈에 보기

- 설정 로딩: [`config/io.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/config/io.py)
- 상태 모델: [`sim/models.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/models.py)
- 물리엔진: [`sim/physics.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/physics.py)
- Gym 환경: [`envs/solar_lander_env.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/envs/solar_lander_env.py)
- Pygame 게임: [`game/playable.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/game/playable.py)
- 실행 진입점: [`cli.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/cli.py)

## 사용자 관점 핵심 기능

- 시나리오에 따라 태양 포함 여부와 행성 개수를 바꿀 수 있습니다.
- `configs/lab_solar_system.toml`로 시간 제한, 충돌 종료, 착륙 종료를 끈 실험실 모드를 바로 실행할 수 있습니다.
- 우주선은 연속형 4차원 액션으로 조작됩니다.
- 상태에는 위치, 속도, 가속도, 자세, 각속도, 현재 회전 방향, 다리 2개 접촉 여부, 잔여 연료량이 포함됩니다.
- 목표 행성까지의 진행과 착륙 성공 여부를 RL 환경과 게임에서 함께 확인할 수 있습니다.
- 실시간 튜닝 패널과 TOML 설정 파일을 통해 천체별 중력 파라미터와 수치 실험을 빠르게 반복할 수 있습니다.
- 행성 `phase`를 TOML에서 비워두면 reset 때마다 새 각도로 시작하고, 오른쪽 패널의 `행성 위치 랜덤 시작`으로 전체 랜덤 시작도 켜고 끌 수 있습니다.
- 오른쪽 패널에서 `성공 시 종료`, `시간 초과 시 종료` 같은 종료 규칙을 바로 켜고 끌 수 있습니다.
- 플레이 모드는 실행 시 `--control-scheme qe` 또는 `--control-scheme jl`로 고를 수 있습니다.
- `QE` 스킴에서는 `WASDQE`만 입력으로 사용하고, `Q/E`는 기본적으로 상수 각속도 회전 모드로 동작하며 패널에서 토크 모드로 바꿔 비교 실험할 수 있습니다.
- `JL` 스킴에서는 `WASDJL`만 입력으로 사용하고, `J/L`은 선형 이동과 토크가 함께 걸리는 오프셋 추력으로 동작합니다.
- 게임 화면은 전체 태양계 메인 맵과 우주선 확대 추적 inset을 함께 보여줍니다.

## 조작 요약

- `W/S`: 메인 추력
- `A/D`: 질량 중심을 지나는 좌우 추력
- `--control-scheme qe`: `W/S`, `A/D`, `Q/E` 사용
- `--control-scheme jl`: `W/S`, `A/D`, `J/L` 사용
- `J/L`: 회전 효과가 섞이는 좌우 추력
- `Q/E`: 기본은 상수 각속도 회전, 패널에서 토크 모드로 전환 가능
- `R`: 리셋
- `P`: 일시정지
- `1/2/3`: 카메라 전환
- `Z/X`: 줌
- 우측 하단에 우주선 확대 추적 뷰가 자동으로 표시됩니다.
- `T`: 튜닝 패널 보이기/숨기기
- `방향키 위/아래`: 튜닝 파라미터 선택
- `방향키 좌/우`: 선택한 값의 가장 작은 유효 자리부터 조정
- `방향키 좌/우 길게 누르기`: 값이 천천히 가속되며 연속 조정되고, 키를 떼는 순간 한 번 적용
- `방향키 위/아래 길게 누르기`: 파라미터 선택이 천천히 가속되며 이동
- `Shift + 방향키 좌/우`: 더 큰 폭으로 더 빠르게 조정
- 한글 입력기 상태여도 물리 키 위치 기준으로 같은 조작이 유지됩니다.
- `F5`: 설정 파일 다시 불러오기
- `F6`: 현재 튜닝 값을 저장

## 문서 안내

- 문서 인덱스: [`docs/README.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/README.md)
- 사용자 가이드: [`docs/user-guide.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/user-guide.md)
- 튜닝 퀵가이드: [`docs/tuning-quickstart.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/tuning-quickstart.md)
- 개발자 가이드: [`docs/developer-guide.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/developer-guide.md)
- 아키텍처: [`docs/architecture.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/architecture.md)
- 물리 모델: [`docs/physics-model.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/physics-model.md)
- 관측/액션 스펙: [`docs/observation-and-action-spec.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/observation-and-action-spec.md)
- 파일 맵: [`docs/file-map.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/file-map.md)

## 유지보수 원칙

- 루트 README는 프로젝트 메인 안내서로 유지합니다.
- 하위 시스템의 깊은 설명은 `docs/`와 폴더별 `README.md`에 둡니다.
- 코드 이해를 돕기 위해 각 Python 파일에는 모듈 docstring을 넣습니다.
- 시뮬레이터 수치 조정은 우선 [`configs/default_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/default_solar_system.toml)에서 수행합니다.
