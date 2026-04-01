# Simulation Package

이 폴더는 시뮬레이터의 핵심입니다.

## 구성

- [`models.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/models.py)
  설정 구조와 런타임 상태 구조
- [`physics.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/sim/physics.py)
  중력, 공전, 추력, 접촉, 착륙 판정

## 다른 계층과의 관계

- `envs/`는 이 폴더의 상태를 관측 벡터로 바꿉니다.
- `game/`는 이 폴더의 상태를 화면으로 바꿉니다.

