"""Exact castle build price and legality as jittable JAX operations."""
import jax.numpy as jnp

from generals.modifiers.build_castles import (
    BASE_COST,
    PROXIMITY_DECAY,
    PROXIMITY_PENALTY,
    PROXIMITY_RADIUS,
)

# Keep the training mask faithful to the environment's legality rule. Bots may
# still learn that spending their last armies is strategically bad, but legal
# actions must not be hidden from PPO by a hand-written reserve heuristic.
BUILD_MIN_RESERVE = 0


def castle_price_map(obs) -> jnp.ndarray:
    """Build price at every cell, matching build_castles.build_cost_grid.

    The engine deliberately uses shifted array additions. Keeping the same
    lowering here avoids ROCm instability seen when scipy's 2-D convolution
    was nested inside the rollout's vmap + scan + pmap.
    """
    height, width = obs.armies.shape
    structures = ((obs.generals | obs.castles) & obs.owned_cells).astype(jnp.int32)
    radius = PROXIMITY_RADIUS
    padded = jnp.pad(structures, radius)
    cost = jnp.full((height, width), BASE_COST, dtype=jnp.int32)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            surcharge = (
                PROXIMITY_PENALTY
                - PROXIMITY_DECAY * (abs(dr) + abs(dc))
            )
            if surcharge > 0:
                shifted = padded[
                    radius + dr:radius + dr + height,
                    radius + dc:radius + dc + width,
                ]
                cost = cost + surcharge * shifted
    return cost


def build_legality_mask(obs) -> jnp.ndarray:
    """(H, W) bool: True where we could build a castle this turn --
    owned, currently plain (not general/castle/mountain), and affordable."""
    plain_owned = obs.owned_cells & ~obs.generals & ~obs.castles & ~obs.mountains
    price = castle_price_map(obs)
    affordable = obs.armies >= (price + BUILD_MIN_RESERVE)
    return plain_owned & affordable


def full_action_mask(obs) -> jnp.ndarray:
    """(H, W, 5) bool: [move_up, move_down, move_left, move_right, build].
    Split-move legality is identical to full-move legality (same
    destination), so this one mask covers both move heads in network.py."""
    from generals.core.action import compute_valid_move_mask_obs
    move_mask = compute_valid_move_mask_obs(obs)          # (H, W, 4)
    build_mask = build_legality_mask(obs)[..., None]
    return jnp.concatenate([move_mask, build_mask], axis=-1)
