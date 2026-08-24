"""Tests for competition-specific derived observation planes."""

import unittest

import jax.numpy as jnp
import jax.random as jrandom

from config import Config
from networks import build_network
from networks.transformer import engineered_board_features


class EngineeredFeatureTests(unittest.TestCase):
    def test_feature_planes_capture_rules_and_legality(self):
        obs = jnp.zeros((38, 3, 3), dtype=jnp.float32)
        obs = obs.at[1, 1, 1].set(0.2)   # ten friendly armies after normalization
        obs = obs.at[10, 1, 1].set(1.0)  # owned
        obs = obs.at[11, 1, 2].set(1.0)  # visible adjacent opponent
        obs = obs.at[14].set(16.0)       # deathtouch turn 800
        obs = obs.at[15].set(0.25)       # quarter of production cycle
        legal = jnp.zeros((3, 3, 5), dtype=jnp.bool_)
        legal = legal.at[1, 1, 0].set(True)
        legal = legal.at[1, 1, 4].set(True)

        features = engineered_board_features(obs, legal)

        self.assertEqual(features.shape, (12, 3, 3))
        self.assertAlmostEqual(float(features[4, 1, 1]), 0.25)
        self.assertEqual(float(features[5, 1, 1]), 1.0)
        self.assertEqual(float(features[7, 1, 1]), 1.0)
        self.assertTrue(bool(jnp.all(features[8] == 1.0)))
        self.assertAlmostEqual(float(features[9, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(features[10, 0, 0]), 0.0, places=6)

    def test_feature_network_runs_without_changing_external_adapter(self):
        cfg = Config(
            network="feature_conv_factorized_history_transformer",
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
        legal = jnp.zeros((3, 3, 5), dtype=jnp.bool_)
        temporal = jnp.zeros((2, 512), dtype=jnp.float32)

        logits, value, _ = network._forward(obs, legal, temporal)

        self.assertEqual(network.local_stem.input_projection.in_channels, 50)
        self.assertEqual(logits.shape, (90,))
        self.assertTrue(bool(jnp.isfinite(value)))


if __name__ == "__main__":
    unittest.main()
