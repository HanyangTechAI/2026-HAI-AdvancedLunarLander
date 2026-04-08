# Configurations

이 폴더는 시나리오 설정 파일을 보관합니다.

현재 기본 시나리오는 [`default_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/default_solar_system.toml)입니다.

이 파일을 수정하면 다음이 함께 바뀝니다.

- pygame 게임
- CLI 시뮬레이터
- Gymnasium 환경

행성은 `[[planets]]` 블록 개수만큼 생성됩니다.

- 블록을 더 추가하면 행성이 늘어납니다.
- 블록을 지우면 행성이 줄어듭니다.
- 각 행성의 `name`, `color`, `radius`, `gravity_parameter`를 직접 바꿀 수 있습니다.

예시 시나리오:

- [`default_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/default_solar_system.toml)
  태양 1개와 행성 4개가 있는 기본 버전
- [`sunless_orbits.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/sunless_orbits.toml)
  태양 없이 공전하는 행성들만 있는 버전
- [`single_planet_only.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/single_planet_only.toml)
  행성 하나만 있는 단일 착륙 버전
- [`lab_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/lab_solar_system.toml)
  시간 제한, 충돌 종료, 착륙 종료를 끈 실험실 버전

행성 시작 각도는 `phase`로 고정할 수 있습니다.

- `phase`를 쓰면 그 각도로 시작합니다.
- `phase`를 아예 빼면 reset 때마다 새 각도를 뽑습니다.
- 게임 패널의 `행성 위치 랜덤 시작`을 켜면 `phase`가 있어도 모든 행성을 매번 랜덤 시작으로 덮어씁니다.

`[rules]` 섹션에서는 종료 조건을 제어할 수 있습니다.

- `terminate_on_success`
- `terminate_on_wrong_body_landing`
- `terminate_on_escape`
- `terminate_on_timeout`

`[ship]` 섹션에서는 `Q/E` 회전 속도, 무입력 자동 감속, 다리 조인트 값을 튜닝할 수 있습니다.

참고:

- `constant_rotation_speed`는 `uv run -m advanced_lunar_lander play --control-scheme qe ...`로 실행했을 때의 `Q/E` 입력에 적용됩니다.
- `uv run -m advanced_lunar_lander play --control-scheme jl ...`로 실행하면 조작키는 `WASDJL`만 활성화되고 `Q/E`는 비활성화됩니다.
- 액션 의미가 모드에 따라 어떻게 달라지는지는 루트 문서 [`ACTION_MODES.md`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/ACTION_MODES.md)에 정리돼 있습니다.
