import torch


def refine_state(state: torch.Tensor) -> torch.Tensor:
    BODY_SIZE = 11
    BODY_START = 21

    POS_SCALE = 1000.0
    VEL_SCALE = 100.0
    ANG_VEL_SCALE = 10.0

    # ship features
    ship_pos_x = state[..., 1]
    ship_pos_y = state[..., 2]

    ship_vel_x = state[..., 3]
    ship_vel_y = state[..., 4]

    ship_angle = state[..., 9]
    angular_velocity = state[..., 10]

    # body features: (..., num_bodies, 11)
    bodies = state[..., BODY_START:].reshape(*state.shape[:-1], -1, BODY_SIZE)

    body_x = bodies[..., 0]
    body_y = bodies[..., 1]

    # body feature 구조 기준
    # index 8: is_target_planet
    # index 9: is_source_planet
    target_mask = bodies[..., 8]
    source_mask = bodies[..., 9]

    eps = 1e-6

    # flag를 이용해서 진짜 source/target body 위치 추출
    target_x = (body_x * target_mask).sum(dim=-1) / (target_mask.sum(dim=-1) + eps)
    target_y = (body_y * target_mask).sum(dim=-1) / (target_mask.sum(dim=-1) + eps)

    source_x = (body_x * source_mask).sum(dim=-1) / (source_mask.sum(dim=-1) + eps)
    source_y = (body_y * source_mask).sum(dim=-1) / (source_mask.sum(dim=-1) + eps)

    # relative coordinates
    rel_source_x = source_x - ship_pos_x
    rel_source_y = source_y - ship_pos_y

    rel_target_x = target_x - ship_pos_x
    rel_target_y = target_y - ship_pos_y

    source_dist = torch.sqrt(rel_source_x ** 2 + rel_source_y ** 2)
    target_dist = torch.sqrt(rel_target_x ** 2 + rel_target_y ** 2)

    source_angle = torch.atan2(rel_source_y, rel_source_x)
    target_angle = torch.atan2(rel_target_y, rel_target_x)

    source_bearing = source_angle - ship_angle
    target_bearing = target_angle - ship_angle

    refined = torch.stack(
        [
            torch.sin(ship_angle),
            torch.cos(ship_angle),
            angular_velocity / ANG_VEL_SCALE,
            ship_vel_x / VEL_SCALE,
            ship_vel_y / VEL_SCALE,
            target_dist / POS_SCALE,
            torch.sin(target_bearing),
            torch.cos(target_bearing),
            source_dist / POS_SCALE,
            torch.sin(source_bearing),
            torch.cos(source_bearing),
        ],
        dim=-1,
    )

    return refined