"""Exact D4 board/action transformations for rollout-time augmentation."""

import jax
import jax.numpy as jnp


# Maps an original direction to its transformed direction for each symmetry.
# Directions are up, down, left, right. Codes 0..3 are CCW rotations;
# codes 4..7 reflect left/right first, then apply the corresponding rotation.
_DIRECTION_MAPS = jnp.asarray([
    [0, 1, 2, 3],
    [2, 3, 1, 0],
    [1, 0, 3, 2],
    [3, 2, 0, 1],
    [0, 1, 3, 2],
    [2, 3, 0, 1],
    [1, 0, 2, 3],
    [3, 2, 1, 0],
], dtype=jnp.int32)


def transform_spatial(values, code):
    """Transform the final two square spatial axes using a D4 code."""
    branches = (
        lambda x: x,
        lambda x: jnp.rot90(x, 1, axes=(-2, -1)),
        lambda x: jnp.rot90(x, 2, axes=(-2, -1)),
        lambda x: jnp.rot90(x, 3, axes=(-2, -1)),
        lambda x: jnp.flip(x, axis=-1),
        lambda x: jnp.rot90(jnp.flip(x, axis=-1), 1, axes=(-2, -1)),
        lambda x: jnp.rot90(jnp.flip(x, axis=-1), 2, axes=(-2, -1)),
        lambda x: jnp.rot90(jnp.flip(x, axis=-1), 3, axes=(-2, -1)),
    )
    return jax.lax.switch(code, branches, values)


def inverse_code(code):
    """Return the D4 code that reverses ``code``."""
    return jnp.where(code < 4, (-code) % 4, code).astype(jnp.int32)


def _transform_position(row, col, size, code):
    branches = (
        lambda rc: (rc[0], rc[1]),
        lambda rc: (size - 1 - rc[1], rc[0]),
        lambda rc: (size - 1 - rc[0], size - 1 - rc[1]),
        lambda rc: (rc[1], size - 1 - rc[0]),
        lambda rc: (rc[0], size - 1 - rc[1]),
        lambda rc: (rc[1], rc[0]),
        lambda rc: (size - 1 - rc[0], rc[1]),
        lambda rc: (size - 1 - rc[1], size - 1 - rc[0]),
    )
    return jax.lax.switch(code, branches, (row, col))


def transform_action(action, size, code):
    """Map an engine action from the original board into transformed space."""
    kind, row, col, direction, split = action.astype(jnp.int32)
    new_row, new_col = _transform_position(row, col, size, code)
    new_direction = _DIRECTION_MAPS[code, direction]

    move = jnp.asarray(
        [kind, new_row, new_col, new_direction, split], dtype=jnp.int32)
    build = jnp.asarray(
        [2, new_row, new_col, 0, 0], dtype=jnp.int32)
    passed = jnp.asarray([1, 0, 0, 0, 0], dtype=jnp.int32)
    return jnp.where(kind == 1, passed, jnp.where(kind == 2, build, move))


def inverse_transform_action(action, size, code):
    return transform_action(action, size, inverse_code(code))


def transform_action_mask(mask, code):
    """Transform (H,W,5) move/build legality into transformed space."""
    move_planes = jnp.transpose(mask[..., :4], (2, 0, 1))
    transformed_moves = transform_spatial(move_planes, code)
    # Original direction -> new direction; invert to index by new direction.
    transformed_moves = transformed_moves[jnp.argsort(_DIRECTION_MAPS[code])]
    build = transform_spatial(mask[..., 4], code)
    return jnp.concatenate([
        jnp.transpose(transformed_moves, (1, 2, 0)),
        build[..., None],
    ], axis=-1)


def transform_augmented_observation(obs, code):
    """Transform augmented (C,H,W) input and repair coordinate planes."""
    transformed = transform_spatial(obs, code)
    size = obs.shape[-1]
    coords_x = jnp.broadcast_to(
        jnp.arange(size, dtype=obs.dtype)[None] / (size - 1),
        (size, size),
    )
    coords_y = jnp.broadcast_to(
        jnp.arange(size, dtype=obs.dtype)[:, None] / (size - 1),
        (size, size),
    )
    return transformed.at[22].set(coords_x).at[23].set(coords_y)
