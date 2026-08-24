"""Tests for the efficient local board stem."""

import unittest

import jax
import jax.numpy as jnp
import jax.random as jrandom

from config import Config
from networks import build_network
from networks.transformer import LocalConvStem


class LocalConvStemTests(unittest.TestCase):
    def test_stem_is_shape_preserving_and_depthwise(self):
        stem = LocalConvStem(38, 16, key=jrandom.PRNGKey(0))
        board = jrandom.normal(jrandom.PRNGKey(1), (38, 9, 9))
        output = stem(board)

        self.assertEqual(output.shape, (16, 9, 9))
        self.assertTrue(bool(jnp.all(jnp.isfinite(output))))
        self.assertEqual(stem.depthwise.groups, 16)

        parameter_count = sum(
            leaf.size
            for leaf in jax.tree.leaves(stem)
            if isinstance(leaf, jax.Array)
        )
        dense_two_layer_count = 38 * 16 * 9 + 16 * 16 * 9
        self.assertLess(parameter_count, dense_two_layer_count)

    def test_registered_conv_factorized_network_runs(self):
        cfg = Config(
            network="conv_factorized_history_transformer",
            pad_to=3,
            min_grid_size=3,
            max_grid_size=3,
            depth=1,
            embed_dim=24,
            n_head=4,
            ff_factor=2,
            patch_size=3,
            conv_dim=16,
            use_bf16=False,
            num_envs=2,
            num_steps=2,
            minibatch_size=4,
            adv_top_frac=1.0,
        )
        network = build_network(cfg, jrandom.PRNGKey(2))
        obs = jnp.zeros((38, 3, 3), dtype=jnp.float32)
        legal = jnp.zeros((3, 3, 5), dtype=jnp.bool_)
        legal = legal.at[1, 1, 0].set(True)
        temporal = jnp.zeros((2, 512), dtype=jnp.float32)

        logits, value, _ = network._forward(obs, legal, temporal)

        self.assertEqual(logits.shape, (90,))
        self.assertTrue(bool(jnp.all(jnp.isfinite(logits))))
        self.assertTrue(bool(jnp.isfinite(value)))


if __name__ == "__main__":
    unittest.main()
