"""Regression tests for the hierarchical source/mode/pass policy."""

import unittest

import jax.numpy as jnp
import jax.random as jrandom

from config import Config
from networks import build_network
from networks.common import prepare_action_mask
from networks.transformer import factorized_action_log_probs


class FactorizedDistributionTests(unittest.TestCase):
    def test_registered_network_runs_full_forward(self):
        cfg = Config(
            network="factorized_history_transformer",
            pad_to=3,
            min_grid_size=3,
            max_grid_size=3,
            depth=1,
            embed_dim=24,
            n_head=4,
            ff_factor=2,
            patch_size=3,
            use_bf16=False,
            num_envs=2,
            num_steps=2,
            minibatch_size=4,
            adv_top_frac=1.0,
        )
        network = build_network(cfg, jrandom.PRNGKey(0))
        obs = jnp.zeros((38, 3, 3), dtype=jnp.float32)
        legal = jnp.zeros((3, 3, 5), dtype=jnp.bool_)
        legal = legal.at[1, 1, 0].set(True)
        temporal = jnp.zeros((2, 512), dtype=jnp.float32)

        logits, value, _ = network._forward(obs, legal, temporal)
        probs = jnp.exp(logits)

        self.assertEqual(logits.shape, (90,))
        self.assertTrue(bool(jnp.isfinite(value)))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)

    def test_distribution_is_normalized_and_exactly_masked(self):
        legal = jnp.zeros((3, 3, 5), dtype=jnp.bool_)
        legal = legal.at[0, 1, 0].set(True)
        legal = legal.at[1, 2, 3].set(True)
        legal = legal.at[2, 0, 4].set(True)
        penalties = prepare_action_mask(legal, 3, allow_pass=True)

        log_probs = factorized_action_log_probs(
            jnp.zeros((3, 3)),
            jnp.zeros((9, 3, 3)),
            jnp.asarray(0.0),
            penalties,
        ).reshape(10, 3, 3)
        probs = jnp.exp(log_probs)
        valid = penalties == 0.0

        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(probs[~valid].sum()), 0.0, places=7)
        self.assertGreater(float(probs[8, 0, 0]), 0.0)
        self.assertAlmostEqual(float(probs[8].sum()), float(probs[8, 0, 0]))

    def test_source_mass_does_not_depend_on_legal_mode_count(self):
        legal = jnp.zeros((2, 2, 5), dtype=jnp.bool_)
        legal = legal.at[0, 0, 0].set(True)
        legal = legal.at[0, 1, :4].set(True)
        penalties = prepare_action_mask(legal, 2, allow_pass=False)

        probs = jnp.exp(factorized_action_log_probs(
            jnp.zeros((2, 2)),
            jnp.zeros((9, 2, 2)),
            jnp.asarray(0.0),
            penalties,
        )).reshape(10, 2, 2)
        first_source_mass = probs[:, 0, 0].sum()
        second_source_mass = probs[:, 0, 1].sum()

        self.assertAlmostEqual(float(first_source_mass), 0.5, places=6)
        self.assertAlmostEqual(float(second_source_mass), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
