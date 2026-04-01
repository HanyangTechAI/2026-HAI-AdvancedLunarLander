# Architecture

## 한 줄 요약

`설정 파일 -> 데이터 모델 -> 물리엔진 -> Gym 환경 / pygame 게임 / CLI` 흐름으로 구성된 단일 코어 아키텍처입니다.

## 왜 이렇게 만들었는가

프로젝트에서 가장 중요한 것은 “같은 태양계와 같은 우주선이 여러 실행 방식에서 동일하게 동작하는 것”입니다.

그래서 다음 구조를 선택했습니다.

- 설정은 TOML 한 곳에서 관리
- 물리 계산은 `sim/physics.py` 한 곳에서 관리
- 게임과 RL 환경은 그 결과를 각자 자기 방식으로 소비

## 계층 구조

1. 설정 계층
   [`configs/default_solar_system.toml`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/configs/default_solar_system.toml)
2. 모델 계층
   [`sim/models.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/models.py)
3. 물리 계층
   [`sim/physics.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/physics.py)
4. 인터페이스 계층
   Gym: [`envs/solar_lander_env.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/envs/solar_lander_env.py)
   Game: [`game/playable.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/game/playable.py)
   CLI: [`cli.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/cli.py)

## 데이터 흐름

1. TOML 파일을 읽는다.
2. `ScenarioConfig`와 관련 데이터클래스를 만든다.
3. `SolarSystemSimulation`이 시나리오를 복제해서 내부 상태를 만든다.
4. 매 스텝마다:
   - 행성 위치와 속도를 공전 규칙으로 계산
   - 우주선에 작용하는 중력과 추력을 계산
   - 속도, 위치, 각속도, 각도를 적분
   - 연료량, 회전 방향, 다리 접촉 여부를 갱신
   - 착륙/충돌/탈출 여부를 판정
5. 결과를:
   - Gym은 관측 벡터와 보상으로 변환
   - Game은 렌더링과 HUD로 변환
   - CLI는 로그 텍스트로 변환

## 설계 장점

- 코드 중복이 줄어듭니다.
- 실험값이 인터페이스마다 달라지는 문제를 줄입니다.
- 테스트가 쉬워집니다.
- 나중에 웹 프론트엔드나 다른 학습 루프를 붙이기 쉽습니다.

