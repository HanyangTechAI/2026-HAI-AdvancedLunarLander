from __future__ import annotations

from typing import Any

import numpy as np


def compute_lander_reward(
    *,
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
    lander_position: Any | None = None,
    lander_velocity: Any | None = None,
    target_position: Any | None = None,
    source_planet: str | None = None,
    step_count: int = 0,
    launch_grace_steps: int = 50,
) -> float:
    action_array = np.asarray(action, dtype=np.float64)
    leg_contact_array = np.asarray(leg_contacts, dtype=np.float64)

    previous_target_distance = float(previous_target_distance)
    target_distance = float(target_distance)
    speed = _vector_norm(lander_velocity)

    reward = 0.0

    # Long episodes can make "stay near the start" look acceptable unless time costs are explicit.
    reward -= 0.03

    distance_delta = previous_target_distance - target_distance
    reward += 0.08 * distance_delta

    alignment = _target_velocity_alignment(lander_position, lander_velocity, target_position)
    if alignment is not None:
        reward += 0.05 * alignment * min(speed, 80.0)

    reward += 0.8 / (1.0 + 0.01 * target_distance)

    reward -= 0.001 * float(np.linalg.norm(action_array))

    near_target_weight = 1.0 / (1.0 + target_distance / 120.0)
    if speed > 0.0:
        reward -= near_target_weight * 0.01 * speed * speed
    else:
        reward -= near_target_weight * 0.006 * float(local_velocity_x) * float(local_velocity_x)
    reward -= near_target_weight * 0.005 * abs(float(angular_velocity))

    if contact is not None:
        body_name = _field(contact, "body_name")
        safe_speed = bool(_field(contact, "safe_speed", False))
        safe_spin = bool(_field(contact, "safe_spin", False))
        hull_contact = bool(_field(contact, "hull_contact", False))
        landed = bool(_field(contact, "landed", False))
        start_body_contact = body_name == source_planet and source_planet != target_planet
        grace_expired = int(step_count) > int(launch_grace_steps)

        if start_body_contact and not grace_expired:
            pass
        elif start_body_contact:
            if landed:
                reward -= 200.0
            if hull_contact:
                reward -= 250.0
            if not landed and not hull_contact:
                reward -= 80.0
        elif body_name == target_planet:
            reward += 8.0 * float(leg_contact_array.sum())

            if safe_speed:
                reward += 8.0
            else:
                reward -= 8.0

            if safe_spin:
                reward += 6.0
            else:
                reward -= 6.0

            if hull_contact:
                reward -= 80.0
            else:
                reward += 10.0

            if landed:
                reward += 40.0
        else:
            if landed:
                reward -= 180.0
            elif hull_contact:
                reward -= 220.0
            else:
                reward -= 80.0

    if success:
        reward += 600.0
    elif terminated:
        if status == "landed_wrong_body":
            reward -= 180.0
        else:
            reward -= 220.0
    elif truncated:
        reward -= 120.0

    return float(reward)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _vector_norm(value: Any | None) -> float:
    if value is None:
        return 0.0
    vector = np.asarray(value, dtype=np.float64)
    return float(np.linalg.norm(vector))


def _target_velocity_alignment(
    lander_position: Any | None,
    lander_velocity: Any | None,
    target_position: Any | None,
) -> float | None:
    if lander_position is None or lander_velocity is None or target_position is None:
        return None

    lander_position = np.asarray(lander_position, dtype=np.float64)
    lander_velocity = np.asarray(lander_velocity, dtype=np.float64)
    target_position = np.asarray(target_position, dtype=np.float64)

    target_vector = target_position - lander_position
    target_norm = np.linalg.norm(target_vector)
    velocity_norm = np.linalg.norm(lander_velocity)
    if target_norm < 1e-6 or velocity_norm < 1e-6:
        return 0.0

    target_dir = target_vector / target_norm
    velocity_dir = lander_velocity / velocity_norm
    return float(np.clip(np.dot(target_dir, velocity_dir), -1.0, 1.0))
