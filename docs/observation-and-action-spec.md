# Observation And Action Spec

이 문서는 `AdvancedLunarLanderEnv`가 외부에 노출하는 RL 인터페이스를 설명합니다.

## Action Space

형태:

```python
Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
```

의미:

1. 메인 추력
2. 질량 중심을 지나는 좌우 추력
3. 회전 효과가 섞이는 좌우 추력
4. 순수 회전 추력

## Observation Space

관측 길이는 시나리오에 포함된 천체 수에 따라 달라집니다.

- 우주선 특징 21개
- 천체 하나당 바디 특징 13개

즉 전체 길이는 `21 + 13 * body_count` 입니다.

현재 예시:

- 기본 시나리오: 태양 1개 + 행성 4개 = `21 + 13*5 = 86`
- 태양 없는 버전: 행성 3개 = `21 + 13*3 = 60`
- 단일 행성 버전: 행성 1개 = `21 + 13*1 = 34`

## 우주선 특징 21개

순서:

1. elapsed_time
2. ship.position.x
3. ship.position.y
4. ship.velocity.x
5. ship.velocity.y
6. ship.acceleration.x
7. ship.acceleration.y
8. cos(ship.angle)
9. sin(ship.angle)
10. ship.angle
11. ship.angular_velocity
12. ship.angular_acceleration
13. ship.rotation_direction
14. ship.fuel
15. ship.current_mass
16. ship.local_velocity.x
17. ship.local_velocity.y
18. ship.local_acceleration.x
19. ship.local_acceleration.y
20. ship.leg_contacts.left
21. ship.leg_contacts.right

요청하신 항목과의 대응:

- 현재 회전 방향: `ship.rotation_direction`
- 다리 2개 접촉 여부: `ship.leg_contacts.left`, `ship.leg_contacts.right`
- 잔여 연료량: `ship.fuel`

## 천체 특징 13개

각 천체는 아래 순서로 추가됩니다.

1. body.position.x
2. body.position.y
3. body.velocity.x
4. body.velocity.y
5. body.radius
6. body.gravity_parameter
7. body.orbit_radius
8. body.orbit_period
9. body.landing_pad_angle
10. body.landing_pad_half_angle
11. is_target_planet
12. is_source_planet
13. is_sun

추가 순서는 현재 시나리오에 들어 있는 천체 순서를 따릅니다.

- 태양이 있으면 `sun`이 먼저 옵니다.
- 그 뒤에 `[[planets]]`에 적힌 순서대로 행성이 이어집니다.

## Reward 개요

보상은 다음 요소의 합입니다.

- 타깃 표면까지 가까워지는 진행 보상
- 매 스텝 생존 비용
- 액션 크기 패널티
- 각속도 패널티
- 횡방향 속도 패널티
- 타깃 패드 근처 접촉 보너스
- 성공 착륙 큰 보너스
- 충돌/오착륙/시간초과 패널티

세부 구현은 [`solar_lander_env.py`](/Users/younhj/Desktop/Projects/2026-HAI-AdvancedLunarLander/src/advanced_lunar_lander/envs/solar_lander_env.py)에 있습니다.
