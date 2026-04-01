# File Map

이 문서는 파일별 역할을 빠르게 찾기 위한 안내서입니다.

## 루트

- [`README.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/README.md)
  프로젝트 메인 안내서
- [`pyproject.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/pyproject.toml)
  패키지 설정, 의존성, CLI 엔트리포인트

## 설정

- [`configs/default_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/default_solar_system.toml)
  기본 실험 시나리오

## 소스 코드

- [`src/advanced_lunar_lander/__init__.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/__init__.py)
  패키지 초기화와 Gym 환경 등록
- [`src/advanced_lunar_lander/__main__.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/__main__.py)
  `python -m advanced_lunar_lander` 진입점
- [`src/advanced_lunar_lander/cli.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/cli.py)
  실행용 CLI

### config

- [`src/advanced_lunar_lander/config/io.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/config/io.py)
  TOML 로드/세이브

### sim

- [`src/advanced_lunar_lander/sim/models.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/models.py)
  데이터 구조 정의
- [`src/advanced_lunar_lander/sim/physics.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/physics.py)
  실제 물리 업데이트 로직

### envs

- [`src/advanced_lunar_lander/envs/solar_lander_env.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/envs/solar_lander_env.py)
  RL 인터페이스

### game

- [`src/advanced_lunar_lander/game/playable.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/game/playable.py)
  인터랙티브 게임, HUD, 튜닝 UI

## 테스트

- [`tests/test_config.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/tests/test_config.py)
  기본 설정 로드 테스트
- [`tests/test_env.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/tests/test_env.py)
  환경 스모크 테스트

## 어떤 파일부터 보면 좋은가

- 전체 흐름: [`docs/architecture.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/docs/architecture.md)
- 물리 이해: [`src/advanced_lunar_lander/sim/physics.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/physics.py)
- RL 이해: [`src/advanced_lunar_lander/envs/solar_lander_env.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/envs/solar_lander_env.py)
- 플레이 경험 이해: [`src/advanced_lunar_lander/game/playable.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/game/playable.py)

