from __future__ import annotations

from typing import Any

import numpy as np


def compute_lander_reward(
    *,
    previous_source_distance: float,
    source_distance: float,
    previous_target_distance: float,
    target_distance: float,
    action: Any,
    angular_velocity: float,
    local_velocity_x: float,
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

    if delta_distance >= 0:
        progress_reward = delta_distance * 0.25
    else:
        progress_reward = delta_distance * 0.05

    reward = progress_reward

    distance_bonus = 1.0 / (1.0 + 0.01 * float(target_distance))
    reward += 0.1 * distance_bonus

    # 출발 행성에서 멀어질수록 보상

    source_escape_delta = float(source_distance) - float(previous_source_distance)

    SOURCE_ESCAPE_DISTANCE = 150.0
    SOURCE_NEAR_DISTANCE = 80.0

    # 출발 행성 근처에서는 멀어지는 행동 보상
    if float(source_distance) < SOURCE_ESCAPE_DISTANCE and source_escape_delta > 0:
        reward += source_escape_delta * 0.05

    # 출발 행성 근처에서 다시 가까워지는 행동 패널티
    if float(source_distance) < SOURCE_ESCAPE_DISTANCE and source_escape_delta < 0:
        reward += source_escape_delta * 0.12

    # 출발 행성에서 어느 정도 벗어난 상태를 유지하면 작은 보상
    if float(source_distance) >= SOURCE_ESCAPE_DISTANCE:
        reward += 0.05

    # 출발 행성에 너무 가까우면 체류 패널티
    if float(source_distance) < SOURCE_NEAR_DISTANCE:
        reward -= 0.08

    reward -= 0.02
    reward -= 0.001 * float(np.linalg.norm(action_array))
    reward -= 0.0015 * abs(float(angular_velocity))
    reward -= 0.0008 * float(local_velocity_x) * float(local_velocity_x)

    contact_body = _field(contact, "body_name") if contact is not None else None

    if contact_body is not None and contact_body != target_planet:
        reward -= 10.0

    if contact_body == target_planet:
        reward += 0.25 * float(leg_contact_array.sum())
        if (
            _field(contact, "safe_speed")
            and _field(contact, "safe_spin")
            and not _field(contact, "hull_contact")
        ):
            reward += 0.2

    if success:
        reward += 350.0
    elif terminated:
        if status == "landed_wrong_body":
            reward -= 200.0
        else:
            reward -= 140.0
    elif truncated:
        reward -= 20.0

    return float(reward)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)
