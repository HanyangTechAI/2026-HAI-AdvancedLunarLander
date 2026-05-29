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

    TARGET_SLOW_DISTANCE = 180.0

    if float(target_distance) >= TARGET_SLOW_DISTANCE:
        if delta_distance >= 0:
            progress_reward = delta_distance * 0.40
        else:
            progress_reward = delta_distance * 0.08
    else:
        if delta_distance >= 0:
            progress_reward = delta_distance * 0.05
        else:
            progress_reward = delta_distance * 0.05

    reward = progress_reward

    distance_bonus = 1.0 / (1.0 + 0.01 * float(target_distance))
    reward += 0.3 * distance_bonus

    target_near_bonus_range = 250.0

    if float(target_distance) < target_near_bonus_range:
        local_speed = np.sqrt(
            float(local_velocity_x) ** 2 + float(local_velocity_y) ** 2
        )
        reward -= 0.004 * local_speed

    approach_speed = float(np.clip(target_approach_speed, -30.0, 30.0))


    if float(target_distance) >= TARGET_SLOW_DISTANCE:
        # 목표가 멀리 있을 때는 목표 방향으로 빠르게 가는 것을 보상
        if approach_speed >= 0:
            reward += 0.10 * approach_speed
        else:
            reward += 0.05 * approach_speed
    else:
        # 목표 근처에서는 너무 빠르게 접근하면 패널티
        desired_approach_speed = max(2.0, float(target_distance) / 25.0)

        if approach_speed > 0:
            reward += 0.03 * min(approach_speed, desired_approach_speed)

        if abs(approach_speed) > desired_approach_speed:
            reward -= 0.08 * (abs(approach_speed) - desired_approach_speed)

    # 출발 행성에서 멀어질수록 보상

    SOURCE_NEAR_DISTANCE = 80.0

    # 출발 행성에 너무 가까우면 패널티만 부여
    if float(source_distance) < SOURCE_NEAR_DISTANCE:
        reward -= 0.48

    reward -= 0.02
    reward -= 0.001 * float(np.linalg.norm(action_array))
    reward -= 0.0015 * abs(float(angular_velocity))
    reward -= 0.0008 * float(local_velocity_x) * float(local_velocity_x)

    contact_body = _field(contact, "body_name") if contact is not None else None

    if contact_body is not None and contact_body != target_planet:
        reward -= 100.0

    if contact_body == target_planet:
        reward += 10.0 * float(leg_contact_array.sum())
        if (
            _field(contact, "safe_speed")
            and _field(contact, "safe_spin")
            and not _field(contact, "hull_contact")
        ):
            reward += 100.0

    if success:
        reward += 500.0
    elif terminated:
        if status == "landed_wrong_body":
            reward -= 500.0
        elif contact_body == target_planet:
            reward += 0.0
        else:
            reward -= 140.0
    elif truncated:
        reward -= 20.0

    return float(reward)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)
