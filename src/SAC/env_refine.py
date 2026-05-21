import torch


def refine_state(state: torch.Tensor) -> torch.Tensor:
    BODY_SIZE = 11
    BODY_START = 21

    SOURCE_IDX = 0
    TARGET_IDX = 1

    # ship features
    ship_pos_x = state[..., 1]
    ship_pos_y = state[..., 2]

    ship_vel_x = state[..., 3]
    ship_vel_y = state[..., 4]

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

    refined = torch.stack(
        [
            ship_pos_x,
            ship_pos_y,
            angular_velocity,
            ship_vel_x,
            ship_vel_y,
            rel_source_x,
            rel_source_y,
            rel_target_x,
            rel_target_y,
        ],
        dim=-1,
    )

    return refined
