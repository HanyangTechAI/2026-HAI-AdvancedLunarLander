import torch


def refine_state(state: torch.Tensor) -> torch.Tensor:
    BODY_SIZE = 11
    BODY_START = 21

    SOURCE_IDX = 0
    TARGET_IDX = 1

    POS_SCALE = 1000.0
    VEL_SCALE = 100.0
    ANG_VEL_SCALE = 10.0

    # ship features
    ship_pos_x = state[..., 1]
    ship_pos_y = state[..., 2]

    ship_vel_x = state[..., 3]
    ship_vel_y = state[..., 4]

    ship_angle = state[...,9]
    angular_velocity = state[..., 10]

    # body offsets
    source_offset = BODY_START + SOURCE_IDX * BODY_SIZE
    target_offset = BODY_START + TARGET_IDX * BODY_SIZE

    # source planet position
    source_x = state[..., source_offset + 0]
    source_y = state[..., source_offset + 1]

    # target planet position
    target_x = state[..., target_offset + 0]
    target_y = state[..., target_offset + 1]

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
            ship_vel_x/VEL_SCALE,
            ship_vel_y/VEL_SCALE,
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