# 2026-HAI-AdvancedLunarLander

이 저장소에 현재는 `Advanced Lunar Lander` 시뮬레이션 환경만 들어있음.
Gymnasium의 Custom Environments 템플릿 기반 환경과 이를 실행해서 플레이해볼 수 있는 pygame 게임, 그리고 환경 파라미터 조정을 위한 보조 프로그램으로 구성됨.

## 중요한 폴더 설명 (링크 수정됨)

- [`src/advanced_lunar_lander/`](./src/advanced_lunar_lander)
  물리엔진, `gymnasium` environment, `pygame` 튜닝 플레이어, CLI가 있다고 함
- [`configs/env/`](../configs/env)
  실험용으로 만들 수 있는 시나리오 파일들
- [`tests/`](./tests)
  환경/물리/설정이 제대로 동작하는지에 대한 최소 테스트
- [`ACTION_MODES.md`](./ACTION_MODES.md)
  액션 4차원의 의미와 회전 모드별 차이를 정리한 문서

## 빠른 시작

uv 없으면 설치:

```bash
pip install uv
```

환경 동기화:

```bash
uv sync
```

순수 플레이 모드 (튜닝 패널 없이 선택한 toml 시나리오로 플레이 가능)

```bash
uv run -m advanced_lunar_lander play --config configs/env/default_solar_system.toml
```

튜닝 모드 (기존에 사용하던거. 오른쪽 패널에서 TOML 파라미터를 바로 수정하고 저장 가능)

```bash
uv run -m advanced_lunar_lander tune --config configs/env/default_solar_system.toml
```

`Q/E` 제자리 회전 모드:

```bash
uv run -m advanced_lunar_lander play --config configs/env/default_solar_system.toml --control-scheme qe
```

`J/L` 이동 회전 모드:

```bash
uv run -m advanced_lunar_lander play --config configs/env/default_solar_system.toml --control-scheme jl
```

튜닝 모드에서도 동일하게 `--control-scheme` 사용 가능:

```bash
uv run -m advanced_lunar_lander tune --config configs/env/default_solar_system.toml --control-scheme jl
```

헤드리스(창 안뜨는거) 시뮬레이션:

```bash
uv run -m advanced_lunar_lander simulate --config configs/env/default_solar_system.toml --steps 600 --action "1.0,0.0,0.0,0.0"
```

Gymnasium 환경 스모크(담배 아님) 테스트:

```bash
uv run -m advanced_lunar_lander env-demo --steps 120
```

기본 회귀 테스트:

```bash
uv run pytest
```

## 비고

- `gymnasium` custom environment는 물리엔진을 직접 감싼 래퍼임.
- `play`는 순수 플레이어이고, `tune`은 TOML을 실시간으로 수정하고 저장하는 튜닝 플레이어임.
- 시나리오를 위한 환경 파라미터 변경은 [`configs/env/default_solar_system.toml`](../configs/env/default_solar_system.toml)를 바탕으로 수정하면 됨.
- 액션 Space와 각 액션의 의미는 회전 모드에 따라 달라질 수 있으니, [`ACTION_MODES.md`](./ACTION_MODES.md)를 확인해보고 최종 결정된 것만 남기자.
