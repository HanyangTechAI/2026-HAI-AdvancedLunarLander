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
