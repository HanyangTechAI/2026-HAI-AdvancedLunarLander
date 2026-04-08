# 2026-HAI-Project6jo

이 저장소는 현재 `Advanced Lunar Lander` 시뮬레이션 스택을 중심으로 정리되어 있습니다.  
앞으로는 게임 자체를 크게 확장하기보다는, 이 물리엔진/환경을 기반으로 인공지능 모델과 실험 코드를 함께 두기 좋은 형태를 목표로 합니다.

## 남겨둔 핵심 구성

- [`src/advanced_lunar_lander/`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander)
  물리엔진, `gymnasium` environment, `pygame` 튜닝 플레이어, CLI가 들어 있습니다.
- [`configs/`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs)
  실험용 시나리오 TOML 파일들입니다.
- [`tests/`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/tests)
  환경/물리/설정 로더에 대한 최소 회귀 테스트입니다.
- [`ACTION_MODES.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/ACTION_MODES.md)
  액션 4차원의 의미와 회전 모드별 차이를 정리한 짧은 문서입니다.

## 빠른 시작

환경 동기화:

```bash
uv sync
```

TOML 값을 직접 보면서 조정하려면 플레이어블 튜너를 실행합니다.

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml
```

`Q/E` 회전 스킴:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml --control-scheme qe
```

`J/L` 회전 스킴:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml --control-scheme jl
```

헤드리스 시뮬레이션:

```bash
uv run -m advanced_lunar_lander simulate --config configs/default_solar_system.toml --steps 600 --action "1.0,0.0,0.0,0.0"
```

Gymnasium 환경 스모크 테스트:

```bash
uv run -m advanced_lunar_lander env-demo --steps 120
```

기본 회귀 테스트:

```bash
uv run pytest
```

## 모델 개발 관점에서 중요한 점

- `gymnasium` custom environment는 물리엔진을 직접 감싼 래퍼입니다.
- `pygame` 플레이어는 TOML을 실시간으로 수정하고 저장하는 실험용 튜너 역할을 합니다.
- 시나리오 수치 변경은 우선 [`configs/default_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/default_solar_system.toml)에서 시작하면 됩니다.
- 액션 의미는 회전 모드에 따라 달라질 수 있으므로 학습 전에 [`ACTION_MODES.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/ACTION_MODES.md)를 먼저 확인하는 편이 좋습니다.

## 이후 확장 추천 폴더

모델 개발을 붙일 때는 보통 아래 구조를 추가하면 깔끔합니다.

- `experiments/`
- `train/`
- `artifacts/` 또는 `checkpoints/`
- `scripts/`

현재 저장소는 그 위에 시뮬레이터 기반 레이어만 남겨둔 상태라고 보면 됩니다.
