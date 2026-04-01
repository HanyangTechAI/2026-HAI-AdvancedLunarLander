# Developer Guide

이 문서는 처음 프로젝트에 합류한 개발자가 코드베이스를 이해하고 수정할 수 있도록 돕기 위한 문서입니다.

## 개발 철학

이 하위 시스템은 하나의 물리엔진을 여러 인터페이스가 공유하는 구조를 목표로 합니다.

- 물리는 한 군데에서만 계산한다.
- `pygame`는 시각화와 입력을 맡는다.
- `gymnasium`은 RL 인터페이스만 맡는다.
- 설정은 코드 밖 TOML로 유지한다.

이 원칙 덕분에 수치를 한 번만 바꾸면 게임, 시뮬레이터, RL 환경이 함께 변합니다.

## 주요 진입점

- CLI: [`src/advanced_lunar_lander/cli.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/cli.py)
- 물리엔진: [`src/advanced_lunar_lander/sim/physics.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/physics.py)
- Gym env: [`src/advanced_lunar_lander/envs/solar_lander_env.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/envs/solar_lander_env.py)
- Game: [`src/advanced_lunar_lander/game/playable.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/game/playable.py)

## 개발 시작 순서

1. [`docs/architecture.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/architecture.md)를 읽습니다.
2. [`docs/file-map.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/file-map.md)에서 수정 대상 파일을 찾습니다.
3. 시나리오 변경인지, 물리 로직 변경인지, RL 인터페이스 변경인지 먼저 구분합니다.
4. 수정 후 `pytest`와 필요한 CLI 스모크 테스트를 돌립니다.

## 변경 유형별 추천 수정 위치

시나리오 파라미터 추가:

- [`sim/models.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/models.py) 데이터클래스
- [`config/io.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/config/io.py) 로드/세이브
- [`configs/default_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/default_solar_system.toml) 기본값
- 필요 시 [`game/playable.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/game/playable.py) 튜닝 패널

물리 로직 변경:

- 거의 항상 [`sim/physics.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/physics.py)

관측 벡터 변경:

- [`envs/solar_lander_env.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/envs/solar_lander_env.py)
- 문서 동기화: [`docs/observation-and-action-spec.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/observation-and-action-spec.md)

렌더링이나 조작 UX 변경:

- [`game/playable.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/game/playable.py)

## 검증 방법

기본 테스트:

```bash
./.venv/bin/python -m pytest
```

환경 스모크:

```bash
./.venv/bin/python -m advanced_lunar_lander env-demo --steps 40
```

시뮬레이터 스모크:

```bash
./.venv/bin/python -m advanced_lunar_lander simulate --steps 60 --action "0.8,0.0,0.0,0.0"
```

## 문서 유지 규칙

- 루트 README는 프로젝트 메인 관점으로 유지합니다.
- 하위 시스템 설명은 `docs/`와 각 폴더의 `README.md`에 둡니다.
- 새 Python 파일을 추가할 때는 모듈 docstring을 반드시 넣습니다.
- 상태나 액션 정의가 바뀌면 관련 문서를 함께 업데이트합니다.

