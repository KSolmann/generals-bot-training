"""Tests for conservative tactical greedy-action verification."""

import unittest

import equinox as eqx
import jax.numpy as jnp
import jax.random as jrandom

from config import Config
from networks import build_network
from networks.common import encode_action
from networks.transformer import (
    greedy_action_transformer,
    tactical_verified_action,
)


class TacticalVerifierTests(unittest.TestCase):
    def test_registered_network_uses_verifier_in_jitted_greedy_inference(self):
        cfg = Config(
            network="feature_conv_factorized_history_transformer",
            tactical_verification=True,
            pad_to=3,
            min_grid_size=3,
            max_grid_size=3,
            depth=1,
            embed_dim=24,
            n_head=4,
            ff_factor=2,
            patch_size=3,
            conv_dim=16,
            use_bf16=True,
            num_envs=2,
            num_steps=2,
            minibatch_size=4,
            adv_top_frac=1.0,
        )
        network = build_network(cfg, jrandom.PRNGKey(0))
        obs = jnp.zeros((38, 3, 3), dtype=jnp.float32)
        # Full move carries 2 and wins; half carries 1 and does not.
        obs = obs.at[1, 1, 1].set(3.0)
        obs = obs.at[2, 0, 1].set(1.0)
        obs = obs.at[6, 0, 1].set(1.0)
        obs = obs.at[11, 0, 1].set(1.0)
        obs = obs.at[14].set(799.0)
        mask = jnp.zeros((3, 3, 5), dtype=jnp.bool_)
        mask = mask.at[1, 1, 0].set(True)
        temporal = jnp.zeros((2, 512), dtype=jnp.float32)

        greedy = eqx.filter_jit(greedy_action_transformer)
        action = greedy(network, obs, mask, temporal)

        self.assertTrue(bool(jnp.array_equal(
            action, jnp.asarray([0, 1, 1, 0, 0]))))

    def _position(self, turn, source_army, defender_army):
        obs = jnp.zeros((38, 5, 5), dtype=jnp.float32)
        obs = obs.at[1, 2, 2].set(source_army)
        obs = obs.at[2, 1, 2].set(defender_army)
        obs = obs.at[6, 1, 2].set(1.0)
        obs = obs.at[11, 1, 2].set(1.0)
        obs = obs.at[14].set(float(turn))
        mask = jnp.zeros((5, 5, 5), dtype=jnp.bool_)
        mask = mask.at[2, 2, 0].set(True)
        logits = jnp.full((10 * 25,), -20.0)
        pass_index = encode_action(jnp.asarray([1, 0, 0, 0, 0]), 5)
        attack_index = encode_action(jnp.asarray([0, 2, 2, 0, 0]), 5)
        logits = logits.at[pass_index].set(10.0)
        logits = logits.at[attack_index].set(1.0)
        return obs, mask, logits

    def test_forces_certain_pre_deathtouch_capture(self):
        obs, mask, logits = self._position(799, 8, 5)
        action = tactical_verified_action(logits, obs, mask, 5)
        self.assertTrue(bool(jnp.array_equal(
            action, jnp.asarray([0, 2, 2, 0, 0]))))

    def test_does_not_force_losing_pre_deathtouch_attack(self):
        obs, mask, logits = self._position(799, 4, 5)
        action = tactical_verified_action(logits, obs, mask, 5)
        self.assertEqual(int(action[0]), 1)

    def test_deathtouch_forces_legal_touch_regardless_of_stack(self):
        obs, mask, logits = self._position(800, 2, 50)
        action = tactical_verified_action(logits, obs, mask, 5)
        self.assertTrue(bool(jnp.array_equal(
            action, jnp.asarray([0, 2, 2, 0, 0]))))


if __name__ == "__main__":
    unittest.main()
