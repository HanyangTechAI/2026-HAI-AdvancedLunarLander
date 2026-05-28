import torch


def refine_state(state: torch.Tensor) -> torch.Tensor:
    BODY_SIZE = 11
    BODY_START = 21

    # ship features
    ship_pos_x = state[..., 1]
    ship_pos_y = state[..., 2]
    ship_vel_x = state[..., 3]
    ship_vel_y = state[..., 4]
    angular_velocity = state[..., 10]

    # body features: (..., num_bodies, 11)
    bodies = state[..., BODY_START:].reshape(*state.shape[:-1], -1, BODY_SIZE)

    body_x = bodies[..., 0]
    body_y = bodies[..., 1]

    target_mask = bodies[..., 8]  # is_target_planet
    source_mask = bodies[..., 9]  # is_source_planet

    eps = 1e-6

    target_x = (body_x * target_mask).sum(dim=-1) / (target_mask.sum(dim=-1) + eps)
    target_y = (body_y * target_mask).sum(dim=-1) / (target_mask.sum(dim=-1) + eps)

    source_x = (body_x * source_mask).sum(dim=-1) / (source_mask.sum(dim=-1) + eps)
    source_y = (body_y * source_mask).sum(dim=-1) / (source_mask.sum(dim=-1) + eps)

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