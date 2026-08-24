"""CPU-safe unit tests for frozen-opponent league mechanics."""

import tempfile
import unittest
from pathlib import Path

import jax.numpy as jnp

from config import Config
from generals.core.env import GeneralsEnv
from train.ppo import league_frozen_scale
from train.rollout_league import _learner_winners, _select_seat


class LeagueConfigTests(unittest.TestCase):
    def test_learner_only_rollout_size_controls_minibatches(self):
        with self.assertRaisesRegex(
            ValueError, r"num_steps \* 1 \* num_envs"
        ):
            Config(
                league_enabled=True,
                num_envs=3,
                num_steps=1,
                minibatch_size=2,
                adv_top_frac=1.0,
            )

    def test_requires_at_least_one_opponent_source(self):
        with self.assertRaisesRegex(ValueError, "needs self-play weight"):
            Config(
                league_enabled=True,
                league_self_play_weight=0.0,
            )

    def test_frozen_ramp_requires_self_play_anchor(self):
        with self.assertRaisesRegex(ValueError, "requires positive self-play"):
            Config(
                league_enabled=True,
                league_self_play_weight=0.0,
                league_frozen_warmup_iters=100,
                league_opponents=[{"checkpoint": "snapshot.eqx"}],
            )

    def test_frozen_scale_uses_global_iteration(self):
        self.assertEqual(league_frozen_scale(99, 100, 200), 0.0)
        self.assertEqual(league_frozen_scale(100, 100, 200), 0.0)
        self.assertAlmostEqual(league_frozen_scale(200, 100, 200), 0.5)
        self.assertEqual(league_frozen_scale(300, 100, 200), 1.0)
        self.assertEqual(league_frozen_scale(1000, 100, 200), 1.0)

    def test_rejects_nonpositive_frozen_weight(self):
        with self.assertRaisesRegex(ValueError, "weight must be positive"):
            Config(
                league_enabled=True,
                league_opponents=[{
                    "checkpoint": "snapshot.eqx",
                    "weight": 0.0,
                }],
            )

    def test_yaml_resolves_opponent_paths_from_yaml_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "configs" / "league.yaml"
            config_path.parent.mkdir()
            config_path.write_text(
                "league_opponents:\n"
                "  - checkpoint: ../snapshots/model.eqx\n"
                "    config: ../snapshots/model.yaml\n"
                "snapshot_eval_checkpoints:\n"
                "  - checkpoint: ../snapshots/eval.eqx\n"
                "    config: ../snapshots/eval.yaml\n",
                encoding="utf-8",
            )
            cfg = Config.from_yaml(str(config_path))
            spec = cfg.league_opponent_specs[0]
            expected_dir = Path(tmp) / "snapshots"
            self.assertEqual(
                spec.checkpoint, str(expected_dir / "model.eqx"))
            self.assertEqual(spec.config, str(expected_dir / "model.yaml"))
            snapshot = cfg.snapshot_eval_checkpoints[0]
            self.assertEqual(
                snapshot["checkpoint"], str(expected_dir / "eval.eqx"))
            self.assertEqual(
                snapshot["config"], str(expected_dir / "eval.yaml"))

    def test_competition_pool_rejects_less_than_one_board_per_size(self):
        env = GeneralsEnv(mode="competition", pool_size=15)
        with self.assertRaisesRegex(ValueError, "16 variable board-size"):
            env.reset(jnp.asarray([0, 0], dtype=jnp.uint32))


class LeaguePerspectiveTests(unittest.TestCase):
    def test_selects_each_lane_without_swapping_batch_identity(self):
        player0 = {
            "board": jnp.asarray([[10, 11], [20, 21], [30, 31]])
        }
        player1 = {
            "board": jnp.asarray([[110, 111], [120, 121], [130, 131]])
        }
        chosen = _select_seat(
            player0,
            player1,
            jnp.asarray([True, False, True]),
        )
        expected = jnp.asarray([[10, 11], [120, 121], [30, 31]])
        self.assertTrue(bool(jnp.array_equal(chosen["board"], expected)))

    def test_winner_ids_are_remapped_to_learner_perspective(self):
        winners = jnp.asarray([0, 0, 1, 1, -1, -1])
        learner_is_player0 = jnp.asarray(
            [True, False, True, False, True, False])
        remapped = _learner_winners(winners, learner_is_player0)
        expected = jnp.asarray([0, 1, 1, 0, -1, -1])
        self.assertTrue(bool(jnp.array_equal(remapped, expected)))


if __name__ == "__main__":
    unittest.main()
