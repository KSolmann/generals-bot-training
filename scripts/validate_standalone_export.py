"""Compare an exported standalone policy with its source JAX checkpoint."""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from evals.agent import Agent  # noqa: E402
from generals.core.env import GeneralsEnv  # noqa: E402
from generals.core.game import get_observation  # noqa: E402
from networks import obs_to_array, random_action  # noqa: E402
from networks.castle_mask import full_action_mask  # noqa: E402


def load_runtime(path):
    spec = importlib.util.spec_from_file_location("standalone_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("standalone_main", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument(
        "--game-samples", type=int, default=0,
        help="also compare observations reached by legal random game play",
    )
    args = parser.parse_args()

    cfg = Config.from_yaml(str(args.config))
    source_agent = Agent.from_config(str(args.checkpoint), cfg)
    source = source_agent.network
    runtime = load_runtime(args.standalone_main)
    exported = runtime.Network(str(args.weights))
    rng = np.random.default_rng(1234)
    agreements = 0
    max_error = 0.0
    elapsed = []
    mismatches = []
    for sample_index in range(args.samples):
        obs = rng.normal(0, 0.3, (38, cfg.pad_to, cfg.pad_to)).astype(np.float32)
        # Keep binary/positive channels within their real domains.
        obs[4:14] = (rng.random(obs[4:14].shape) > 0.6).astype(np.float32)
        obs[0:4] = np.abs(obs[0:4]) * 50
        obs[14] = rng.integers(0, 1201)
        obs[15] = (obs[14] % 50) / 50
        obs[16:20] = np.abs(obs[16:20]) * 50
        mask = rng.random((cfg.pad_to, cfg.pad_to, 5)) > 0.35
        temporal = np.abs(rng.normal(20, 10, (2, 512))).astype(np.float32)
        jax_logits = np.asarray(source._forward(jnp.asarray(obs), jnp.asarray(mask), jnp.asarray(temporal))[0])
        started = time.perf_counter()
        numpy_logits = exported.forward((obs, temporal), mask)
        elapsed.append(time.perf_counter() - started)
        source_action = int(np.argmax(jax_logits))
        standalone_action = int(np.argmax(numpy_logits))
        agreements += int(source_action == standalone_action)
        if source_action != standalone_action:
            source_order = np.argsort(jax_logits)[-2:]
            standalone_order = np.argsort(numpy_logits)[-2:]
            mismatches.append({
                "sample": sample_index,
                "source_action": source_action,
                "standalone_action": standalone_action,
                "source_margin": float(
                    jax_logits[source_order[-1]] - jax_logits[source_order[-2]]),
                "standalone_margin": float(
                    numpy_logits[standalone_order[-1]]
                    - numpy_logits[standalone_order[-2]]),
                "source_scores": (
                    float(jax_logits[source_action]),
                    float(jax_logits[standalone_action]),
                ),
                "standalone_scores": (
                    float(numpy_logits[source_action]),
                    float(numpy_logits[standalone_action]),
                ),
            })
        finite = (jax_logits > -1e8) & (numpy_logits > -1e8)
        max_error = max(max_error, float(np.max(np.abs(jax_logits[finite] - numpy_logits[finite]))))
    print(f"argmax agreement: {agreements}/{args.samples}")
    for mismatch in mismatches:
        print(f"mismatch: {mismatch}")
    print(f"maximum finite log-prob error: {max_error:.6g}")
    steady = elapsed[1:] if len(elapsed) > 1 else elapsed
    print(f"standalone forward first: {elapsed[0] * 1000:.1f} ms")
    print(f"standalone steady-state median: {np.median(steady) * 1000:.1f} ms; max: {max(steady) * 1000:.1f} ms")
    game_agreements = 0
    game_mismatches = []
    if args.game_samples:
        env = GeneralsEnv(mode="competition", pool_size=1000)
        key = jrandom.PRNGKey(4321)
        key, pool_key, state_key = jrandom.split(key, 3)
        pool, _ = env.reset(pool_key)
        state = env.init_state(state_key)
        obs_state = source_agent.bundle["init_obs_state"](
            cfg.pad_to, cfg.pad_to)
        for sample_index in range(args.game_samples):
            obs0 = get_observation(state, 0)
            obs1 = get_observation(state, 1)
            raw0 = obs_to_array(obs0)
            mask0 = full_action_mask(obs0)
            mask1 = full_action_mask(obs1)
            augmented, obs_state = source_agent.bundle["augment_obs"](
                raw0, obs_state)
            temporal = jnp.stack([
                obs_state.opponent_army_history,
                obs_state.opponent_land_history,
            ])
            source_logits = np.asarray(source._forward(
                augmented, mask0, temporal)[0])
            standalone_logits = exported.forward(
                (np.asarray(augmented), np.asarray(temporal)), np.asarray(mask0))
            source_action = int(np.argmax(source_logits))
            standalone_action = int(np.argmax(standalone_logits))
            game_agreements += int(source_action == standalone_action)
            if source_action != standalone_action and len(game_mismatches) < 5:
                game_mismatches.append(
                    (sample_index, source_action, standalone_action))
            key, action0_key, action1_key = jrandom.split(key, 3)
            actions = jnp.stack([
                random_action(action0_key, obs0),
                random_action(action1_key, obs1),
            ])
            timestep, state = env.step(state, actions, pool)
            if bool(timestep.terminated | timestep.truncated):
                obs_state = source_agent.bundle["init_obs_state"](
                    cfg.pad_to, cfg.pad_to)
        print(
            f"legal-game argmax agreement: "
            f"{game_agreements}/{args.game_samples}")
        for mismatch in game_mismatches:
            print(f"legal-game mismatch: {mismatch}")
    if agreements != args.samples or game_agreements != args.game_samples:
        raise SystemExit("standalone action mismatch")


if __name__ == "__main__":
    main()
