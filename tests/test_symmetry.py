"""Exact round-trip and legality tests for D4 rollout augmentation."""

import unittest

import jax.numpy as jnp

from networks.symmetry import (
    inverse_code,
    inverse_transform_action,
    transform_action,
    transform_action_mask,
    transform_augmented_observation,
)


class SymmetryTests(unittest.TestCase):
    def test_actions_round_trip_for_all_symmetries(self):
        actions = (
            jnp.asarray([0, 1, 3, 0, 0]),
            jnp.asarray([0, 2, 1, 3, 1]),
            jnp.asarray([2, 3, 2, 0, 0]),
            jnp.asarray([1, 0, 0, 0, 0]),
        )
        for code in range(8):
            for action in actions:
                transformed = transform_action(action, 5, jnp.int32(code))
                restored = inverse_transform_action(
                    transformed, 5, jnp.int32(code))
                self.assertTrue(bool(jnp.array_equal(restored, action)))

    def test_mask_and_observation_round_trip(self):
        mask = jnp.zeros((5, 5, 5), dtype=jnp.bool_)
        mask = mask.at[1, 3, 0].set(True)
        mask = mask.at[2, 1, 3].set(True)
        mask = mask.at[4, 2, 4].set(True)
        obs = jnp.arange(38 * 25, dtype=jnp.float32).reshape(38, 5, 5)
        coords = jnp.arange(5, dtype=jnp.float32) / 4
        obs = obs.at[22].set(jnp.broadcast_to(coords[None], (5, 5)))
        obs = obs.at[23].set(jnp.broadcast_to(coords[:, None], (5, 5)))

        for code in range(8):
            inv = inverse_code(jnp.int32(code))
            transformed_mask = transform_action_mask(mask, jnp.int32(code))
            restored_mask = transform_action_mask(transformed_mask, inv)
            transformed_obs = transform_augmented_observation(
                obs, jnp.int32(code))
            restored_obs = transform_augmented_observation(transformed_obs, inv)
            self.assertTrue(bool(jnp.array_equal(restored_mask, mask)))
            self.assertTrue(bool(jnp.array_equal(restored_obs, obs)))

    def test_transformed_legal_move_stays_legal(self):
        mask = jnp.zeros((5, 5, 5), dtype=jnp.bool_)
        mask = mask.at[1, 3, 0].set(True)
        action = jnp.asarray([0, 1, 3, 0, 1])
        for code in range(8):
            transformed_mask = transform_action_mask(mask, jnp.int32(code))
            transformed_action = transform_action(action, 5, jnp.int32(code))
            _, row, col, direction, _ = transformed_action
            self.assertTrue(bool(transformed_mask[row, col, direction]))


if __name__ == "__main__":
    unittest.main()
