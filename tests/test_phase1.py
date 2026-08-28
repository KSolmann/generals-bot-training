"""CPU-safe regression tests for the V2 training-correctness pass."""

import tempfile
import unittest

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from config import Config
from evals.agent import _try_load
from generals.modifiers import build_castles
from networks import castle_mask
from train import magnet
from train.ppo import ppo_update


class TinyNetwork(eqx.Module):
    """Small policy/value network implementing the trainer's public call API."""

    policy_head: eqx.nn.Linear
    value_head: eqx.nn.Linear

    def __init__(self, key):
        policy_key, value_key = jrandom.split(key)
        self.policy_head = eqx.nn.Linear(1, 2, key=policy_key)
        self.value_head = eqx.nn.Linear(1, 1, key=value_key)

    def __call__(self, obs, mask, temporal, key, action=None):
        del mask, temporal, key
        feature = jnp.asarray([obs[0, 0, 0]])
        logits = self.policy_head(feature)
        probs = jax.nn.softmax(logits)
        action_idx = action[0].astype(jnp.int32)
        logprob = jax.nn.log_softmax(logits)[action_idx]
        entropy = -jnp.sum(probs * jax.nn.log_softmax(logits))
        value = self.value_head(feature)[0]
        return action, value, logprob, entropy, value, probs


class ConfigValidationTests(unittest.TestCase):
    def test_rejects_policy_fraction_smaller_than_one_minibatch(self):
        with self.assertRaisesRegex(ValueError, "fewer than one complete minibatch"):
            Config(
                num_envs=2,
                num_steps=2,
                minibatch_size=4,
                adv_top_frac=0.1,
            )

    def test_rejects_partial_full_critic_minibatch(self):
        with self.assertRaisesRegex(ValueError, "must be divisible"):
            Config(num_envs=3, num_steps=1, minibatch_size=4)

    def test_self_snapshot_history_requires_positive_capacity(self):
        with self.assertRaisesRegex(ValueError, "history_size must be positive"):
            Config(snapshot_eval_self_history_every=500)


class IndependentSamplingTests(unittest.TestCase):
    def test_critic_and_castle_teacher_are_not_policy_filtered(self):
        network = TinyNetwork(jrandom.PRNGKey(0))
        optimizer = optax.sgd(0.0)
        opt_state = optimizer.init(eqx.filter(network, eqx.is_array))

        # Four samples. Policy training keeps only indices 0 and 1, while the
        # castle teacher approves only indices 2 and 3.
        features = jnp.arange(4, dtype=jnp.float32)
        obs = features.reshape(1, 4, 1, 1, 1)
        masks = jnp.zeros((1, 4, 1, 1, 5), dtype=jnp.bool_)
        temporal = jnp.zeros((1, 4, 1), dtype=jnp.float32)
        actions = jnp.zeros((1, 4, 1), dtype=jnp.int32)
        returns = jnp.asarray([[0.0, 0.5, -0.5, 1.0]])
        advantages = jnp.asarray([[1.0, -1.0, 0.1, -0.1]])
        train_mask = jnp.ones((1, 4), dtype=jnp.float32)

        def initial_logprob(x):
            sample_obs = x.reshape(1, 1, 1)
            action = jnp.zeros((1,), dtype=jnp.int32)
            return network(sample_obs, None, None, None, action)[2]

        old_lps = jax.vmap(initial_logprob)(features).reshape(1, 4)

        def castle_teacher(sample_obs, _mask):
            recommend = sample_obs[0, 0, 0] >= 2.0
            return jnp.int32(1), recommend

        def value_loss(value, target):
            return 0.5 * (value - target) ** 2

        values = jax.vmap(
            lambda x: network(
                x.reshape(1, 1, 1), None, None, None,
                jnp.zeros((1,), dtype=jnp.int32),
            )[1]
        )(features)
        expected_value_loss = jnp.mean(
            0.5 * (values - returns.reshape(-1)) ** 2)

        _, _, metrics = ppo_update(
            network,
            opt_state,
            (
                obs,
                masks,
                temporal,
                actions,
                old_lps,
                advantages,
                returns,
                train_mask,
            ),
            optimizer,
            jrandom.PRNGKey(1),
            clip_eps=0.2,
            vf_coef=0.5,
            ent_coef=0.0,
            magnet_coef=0.0,
            castle_magnet_coef=0.05,
            minibatch_size=2,
            value_loss_fn=value_loss,
            policy_idx=jnp.asarray([0, 1]),
            castle_teacher_fn=castle_teacher,
            axis_name=None,
        )

        self.assertAlmostEqual(float(metrics["value_loss"]), float(expected_value_loss), places=5)
        self.assertAlmostEqual(float(metrics["castle_teacher_rate"]), 0.5, places=5)
        self.assertGreater(float(metrics["castle_imitation_loss"]), 0.0)

    def test_legacy_filtered_mode_trains_critic_only_on_selected_samples(self):
        network = TinyNetwork(jrandom.PRNGKey(3))
        optimizer = optax.sgd(0.0)
        opt_state = optimizer.init(eqx.filter(network, eqx.is_array))

        features = jnp.arange(4, dtype=jnp.float32)
        obs = features.reshape(1, 4, 1, 1, 1)
        masks = jnp.zeros((1, 4, 1, 1, 5), dtype=jnp.bool_)
        temporal = jnp.zeros((1, 4, 1), dtype=jnp.float32)
        actions = jnp.zeros((1, 4, 1), dtype=jnp.int32)
        returns = jnp.asarray([[0.0, 0.5, -0.5, 1.0]])
        advantages = jnp.asarray([[1.0, -1.0, 0.1, -0.1]])
        train_mask = jnp.ones((1, 4), dtype=jnp.float32)

        def network_value(x):
            return network(
                x.reshape(1, 1, 1), None, None, None,
                jnp.zeros((1,), dtype=jnp.int32),
            )[1]

        values = jax.vmap(network_value)(features)
        old_lps = jax.vmap(
            lambda x: network(
                x.reshape(1, 1, 1), None, None, None,
                jnp.zeros((1,), dtype=jnp.int32),
            )[2]
        )(features).reshape(1, 4)
        expected_selected_value_loss = jnp.mean(
            0.5 * (values[:2] - returns.reshape(-1)[:2]) ** 2)

        _, _, metrics = ppo_update(
            network,
            opt_state,
            (
                obs, masks, temporal, actions, old_lps, advantages, returns,
                train_mask,
            ),
            optimizer,
            jrandom.PRNGKey(4),
            clip_eps=0.2,
            vf_coef=0.5,
            ent_coef=0.0,
            magnet_coef=0.0,
            castle_magnet_coef=0.0,
            minibatch_size=2,
            value_loss_fn=lambda value, target: 0.5 * (value - target) ** 2,
            policy_idx=jnp.asarray([0, 1]),
            full_data_critic=False,
            axis_name=None,
        )

        self.assertAlmostEqual(
            float(metrics["value_loss"]),
            float(expected_selected_value_loss),
            places=5,
        )


class CastleRuleSourceTests(unittest.TestCase):
    def test_mask_and_magnet_share_engine_constants(self):
        self.assertEqual(castle_mask.BASE_COST, build_castles.BASE_COST)
        self.assertEqual(
            castle_mask.PROXIMITY_PENALTY,
            build_castles.PROXIMITY_PENALTY,
        )
        self.assertEqual(magnet.PROXIMITY_RADIUS, build_castles.PROXIMITY_RADIUS)


class CheckpointDiagnosticsTests(unittest.TestCase):
    def test_broken_checkpoint_reports_both_formats(self):
        network = TinyNetwork(jrandom.PRNGKey(2))
        with tempfile.NamedTemporaryFile(suffix=".eqx") as checkpoint:
            checkpoint.write(b"not an equinox checkpoint")
            checkpoint.flush()
            with self.assertRaisesRegex(RuntimeError, "as either"):
                _try_load(network, checkpoint.name)


if __name__ == "__main__":
    unittest.main()
