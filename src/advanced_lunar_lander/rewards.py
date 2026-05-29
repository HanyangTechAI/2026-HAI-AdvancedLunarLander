from __future__ import annotations

from typing import Any

import numpy as np


def compute_lander_reward(
    *,
    previous_source_distance: float,
    source_distance: float,
    previous_target_distance: float,
    target_distance: float,
    target_approach_speed: float,
    action: Any,
    angular_velocity: float,
    local_velocity_x: float,
    local_velocity_y: float,
    leg_contacts: Any,
    contact: Any,
    success: bool,
    terminated: bool,
    truncated: bool,
    status: str,
    target_planet: str,
) -> float:
    action_array = np.asarray(action, dtype=np.float64)
    leg_contact_array = np.asarray(leg_contacts, dtype=np.float64)

    delta_distance = float(previous_target_distance) - float(target_distance)

    TARGET_SLOW_DISTANCE = 300.0

    # 1. 목표 거리 변화 reward
    # 멀리 있을 때는 목표 접근을 보상하되, 너무 크게 주지 않음
    if float(target_distance) >= TARGET_SLOW_DISTANCE:
        if delta_distance >= 0:
            progress_reward = delta_distance * 0.25
        else:
            progress_reward = delta_distance * 0.08
    else:
        # 목표 근처에서는 돌진 방지를 위해 progress reward를 약하게 유지
        if delta_distance >= 0:
            progress_reward = delta_distance * 0.05
        else:
            progress_reward = delta_distance * 0.05

    reward = progress_reward

    # 2. 목표 행성 근처일수록 작은 추가 보상
    distance_bonus = 1.0 / (1.0 + 0.01 * float(target_distance))
    reward += 0.3 * distance_bonus

    # 3. 목표 근처에서는 감속 유도
    if float(target_distance) < TARGET_SLOW_DISTANCE:
        local_speed = np.sqrt(
            float(local_velocity_x) ** 2 + float(local_velocity_y) ** 2
        )
        reward -= 0.01 * local_speed

    # 4. 목표 방향 접근 속도 reward
    approach_speed = float(np.clip(target_approach_speed, -30.0, 30.0))

    if float(target_distance) >= TARGET_SLOW_DISTANCE:
        # 목표가 멀리 있을 때는 목표 방향으로 가는 속도를 보상
        if approach_speed >= 0:
            reward += 0.10 * approach_speed
        else:
            reward += 0.05 * approach_speed
    else:
        desired_approach_speed = max(1.0, float(target_distance) / 40.0)

        if approach_speed > desired_approach_speed:
            reward -= 0.12 * (approach_speed - desired_approach_speed)

        if approach_speed < -desired_approach_speed:
            reward -= 0.05 * (-desired_approach_speed - approach_speed)

    # 5. 출발 행성 근처 체류 패널티
    SOURCE_NEAR_DISTANCE = 80.0

    if float(source_distance) < SOURCE_NEAR_DISTANCE:
        reward -= 0.20

    # 6. 기본 패널티
    reward -= 0.02
    reward -= 0.001 * float(np.linalg.norm(action_array))
    reward -= 0.0015 * abs(float(angular_velocity))
    reward -= 0.0008 * float(local_velocity_x) * float(local_velocity_x)

    contact_body = _field(contact, "body_name") if contact is not None else None

    # 7. 목표가 아닌 천체 접촉 패널티
    if contact_body is not None and contact_body != target_planet:
        reward -= 10.0

    if contact_body == target_planet:
        # 목표 행성에 도달했다는 것 자체를 보상
        reward += 5.0

        # 다리로 접촉하면 더 좋은 접촉
        reward += 3.0 * float(leg_contact_array.sum())

        # 안전 조건을 만족한 접촉이면 크게 보상
        if (
            _field(contact, "safe_speed")
            and _field(contact, "safe_spin")
            and not _field(contact, "hull_contact")
        ):
            reward += 30.0

    # 9. 최종 성공/실패 reward
    if success:
        reward += 300.0
    elif terminated:
        if status == "landed_wrong_body":
            reward -= 200.0
        elif contact_body == target_planet:
            reward += 0.0
        else:
            reward -= 120.0
    elif truncated:
        reward -= 20.0

    return float(reward)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)