from __future__ import annotations

from typing import Any

import numpy as np


def compute_lander_reward(
    *,
    previous_target_distance: float,
    target_distance: float,
    previous_source_distance: float | None = None,
    source_distance: float | None = None,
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
    progress_reward = 5 * (float(previous_target_distance) - float(target_distance))


    # 목표 수행을 돕기 위해 지속적으로 주어지는 dense reward. (스텝 당 -e < dr < 1 느낌으로 시도)
    reward = progress_reward                                                                    # 기본적으로는 목표 거리 비례 증가
    if previous_source_distance is not None and source_distance is not None:
        source_departure_reward = 5 * max(0.0, float(source_distance) - float(previous_source_distance))
        reward += source_departure_reward                                                       # 출발 행성에서 멀어질수록 보상
    # reward -= 0.005                                                                             # 시간당 reward 감소 (빨리 가게)
    # reward -= 0.002 * float(np.linalg.norm(action_array))                                       # 이건 뭐지?
    # reward -= 0.002 * abs(float(angular_velocity))                                              # 각속도의 크기에 따른 감소
    # reward -= 0.001 * np.sqrt(float(local_velocity_x) ** 2 + float(local_velocity_x) ** 2)      # 방향속도의 크기에 따른 감소

    # if contact is not None and _field(contact, "body_name") == target_planet:
    #     reward += 0.5 * float(leg_contact_array.sum())
    #     if _field(contact, "safe_speed") and _field(contact, "safe_spin") and not _field(contact, "hull_contact"):
    #         reward += 1

    # 종료 타이밍에만 주어지는 sparse reward. (아래에 작성)
    if success:
        reward += 20.0
    elif terminated:
        if status == "landed_wrong_body":
            reward += -10.0
        else:
            reward += 5.0
    elif truncated:
        reward += -3.0

    return float(reward)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)
