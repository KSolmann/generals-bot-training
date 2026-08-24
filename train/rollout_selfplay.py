"""Rollout collection: self-play environment interaction logic."""

import jax
import jax.numpy as jnp
import jax.random as jrandom
import equinox as eqx
from functools import partial

from generals.core.game import get_observation
from networks.castle_mask import full_action_mask
from networks.symmetry import (
    inverse_transform_action,
    transform_action_mask,
    transform_augmented_observation,
)

from networks import (
    obs_to_array,
    reset_done_envs,
)


# ---- Rollout (self-play) ----


@jax.jit
def _observe(states):
    """Extract both player observations and raw network planes."""
    cat = lambda a, b: jax.tree.map(lambda x, y: jnp.concatenate([x, y]), a, b)
    obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(states)
    obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(states)
    obs_both = cat(obs_p0, obs_p1)
    obs_arr = jax.vmap(obs_to_array)(obs_both)
    return obs_p0, obs_p1, obs_both, obs_arr


@jax.jit
def _make_action_masks(obs_both):
    return jax.vmap(full_action_mask)(obs_both)


@partial(jax.jit, static_argnames=["augment_fn"])
def _augment_policy_inputs(obs_arr, osp, augment_fn):
    """Update fog memory and construct transformer temporal features."""
    obs_aug, new_osp = jax.vmap(augment_fn)(obs_arr, osp)
    obs_aug = obs_aug.astype(jnp.bfloat16)
    #obs_aug = obs_aug.astype(jnp.float32)
    temporal = jnp.stack([new_osp.opponent_army_history, new_osp.opponent_land_history], axis=1)
    return obs_aug, temporal, new_osp


@eqx.filter_jit
def _run_policy(network, obs_aug, masks, temporal, keys):
    """Transformer-only compiled boundary."""
    actions, vals, lps, _, _, _ = jax.vmap(network, in_axes=(0, 0, 0, 0, None))(
        obs_aug, masks, temporal, keys, None)
    return actions, vals, lps


def _policy_step(states, network, key, osp, augment_fn):
    """Policy turn composed from small independently compiled GPU programs."""
    obs_p0, obs_p1, obs_both, obs_arr = _observe(states)
    masks = _make_action_masks(obs_both)
    obs_aug, temporal, new_osp = _augment_policy_inputs(obs_arr, osp, augment_fn)
    keys = jrandom.split(key, 2 * states.armies.shape[0] + 1)
    actions, vals, lps = _run_policy(network, obs_aug, masks, temporal, keys[1:])
    return obs_p0, obs_p1, obs_aug, masks, temporal, actions, vals, lps, new_osp, keys[0]


@partial(jax.jit, static_argnames=["env", "reward_fn"])
def _environment_step(states, actions, env, pool, reward_fn, gamma):
    """Simulator/reward half of a rollout turn, deliberately separate from policy."""
    n = states.armies.shape[0]
    a0, a1 = actions[:n], actions[n:]
    env_actions = jnp.stack([a0, a1], axis=1)
    timesteps, new_states = jax.vmap(lambda s, a: env.step(s, a, pool))(states, env_actions)
    terminated, truncated = timesteps.terminated, timesteps.truncated
    winners = timesteps.info.winner
    # win_lose_reward depends only on the winner. Avoid constructing two full
    # post-step observations solely to pass through unused interface slots.
    rewards_p0 = reward_fn(None, None, None, winners, truncated=truncated, gamma=gamma)
    winners_p1 = jnp.where(winners >= 0, 1 - winners, winners)
    rewards_p1 = reward_fn(None, None, None, winners_p1, truncated=truncated, gamma=gamma)
    return (new_states, timesteps.last_state, jnp.concatenate([rewards_p0, rewards_p1]),
            jnp.concatenate([terminated, terminated]), jnp.concatenate([truncated, truncated]),
            jnp.concatenate([winners, winners_p1]))


@partial(jax.jit, static_argnames=["reset_fn"])
def _reset_memory(obs_state, dones, reset_fn):
    return reset_done_envs(obs_state, dones)


def collect_rollout_split(states, env, network, key, num_steps, obs_state_p0, obs_state_p1,
                          grid_size, reward_fn, augment_fn, reset_fn, gamma, pool=None):
    """Single-GPU rollout with policy and environment in separate JIT calls."""
    n = states.armies.shape[0]
    cat = lambda a, b: jax.tree.map(lambda x, y: jnp.concatenate([x, y]), a, b)
    osp = cat(obs_state_p0, obs_state_p1)
    rows = []
    last_pre_reset, last_osp = states, osp

    for _ in range(num_steps):
        obs_p0, obs_p1, obs_aug, masks, temporal, actions, vals, lps, new_osp, key = _policy_step(
            states, network, key, osp, augment_fn)
        new_states, last_pre_reset, rews, terminated, truncated, winners = _environment_step(
            states, actions, env, pool, reward_fn, gamma)
        dones = terminated[:n] | truncated[:n]
        osp = _reset_memory(new_osp, jnp.concatenate([dones, dones]), reset_fn)
        owned_castles = (obs_p0.cities * obs_p0.owned_cells).sum()
        rows.append((obs_aug, masks, temporal, actions, lps, vals, rews, terminated, truncated, winners, owned_castles))
        states, last_osp = new_states, new_osp

    obs, masks, temporal, actions, lps, vals, rews, terminated, truncated, winners, owned_castles = jax.tree.map(
        lambda *xs: jnp.stack(xs), *rows)
    _, _, _, _, _, _, final_val, _, _, _ = _policy_step(
        last_pre_reset, network, key, last_osp, augment_fn)
    next_vals = jnp.concatenate([vals[1:], final_val[None]], axis=0)
    final_osp0 = jax.tree.map(lambda x: x[:n], osp)
    final_osp1 = jax.tree.map(lambda x: x[n:], osp)
    return states, (obs, masks, temporal, actions, lps, vals, next_vals, rews,
                    terminated, truncated, winners, owned_castles), key, final_osp0, final_osp1


@jax.jit(static_argnames=["env", "num_steps", "grid_size", "reward_fn", "augment_fn", "reset_fn", "symmetry_augmentation"])
def collect_rollout(states, env, network, key, num_steps, obs_state_p0, obs_state_p1,
                    grid_size, reward_fn, augment_fn, reset_fn, gamma,
                    symmetry_augmentation=False, pool=None):
    """Collect rollout with self-play: same network plays both sides.

    Concatenates both players into a single 2N batch for obs processing,
    augmentation, and network forward pass. Only splits for env.step and rewards.
    Returns training data with env dimension = 2*N.
    """
    n = states.armies.shape[0]
    step_fn = (lambda s, a: env.step(s, a, pool)) if pool is not None else env.step
    cat = lambda a, b: jax.tree.map(lambda x, y: jnp.concatenate([x, y]), a, b)

    # Combine obs states into single (2N, ...) batch
    osp_init = cat(obs_state_p0, obs_state_p1)

    def scan_body(carry, _):
        states, key, osp, _, _ = carry

        obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(states)
        obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(states)

        # Concat both players: obs_to_array, masks, augment, network — single 2N batch
        obs_both = cat(obs_p0, obs_p1)
        obs_arr = jax.vmap(obs_to_array)(obs_both)
        masks = jax.vmap(full_action_mask)(obs_both)
        obs_aug, new_osp = jax.vmap(augment_fn)(obs_arr, osp)
        obs_aug = obs_aug.astype(jnp.bfloat16)
        #obs_aug = obs_aug.astype(jnp.float32)

        # Extract temporal data from obs state for network
        temporal = jnp.stack([new_osp.opponent_army_history, new_osp.opponent_land_history], axis=1)

        if symmetry_augmentation:
            keys = jrandom.split(key, 4 * n + 1)
            key = keys[0]
            symmetry_codes = jax.vmap(
                lambda k: jrandom.randint(k, (), 0, 8)
            )(keys[1:2 * n + 1])
            obs_aug = jax.vmap(transform_augmented_observation)(
                obs_aug, symmetry_codes)
            masks = jax.vmap(transform_action_mask)(masks, symmetry_codes)
            policy_keys = keys[2 * n + 1:]
        else:
            keys = jrandom.split(key, 2 * n + 1)
            key = keys[0]
            symmetry_codes = jnp.zeros(2 * n, dtype=jnp.int32)
            policy_keys = keys[1:]
        actions, vals, lps, _, _, _ = jax.vmap(network, in_axes=(0, 0, 0, 0, None))(
            obs_aug, masks, temporal, policy_keys, None)

        environment_actions_flat = jax.vmap(
            inverse_transform_action, in_axes=(0, None, 0)
        )(actions, grid_size, symmetry_codes)

        # Split actions for env.step: needs (N, 2, 5)
        a0, a1 = environment_actions_flat[:n], environment_actions_flat[n:]
        env_actions = jnp.stack([a0, a1], axis=1)
        timesteps, new_states = jax.vmap(step_fn)(states, env_actions)

        terminated = timesteps.terminated
        truncated = timesteps.truncated
        dones = terminated | truncated
        winners = timesteps.info.winner

        # Rewards from each player's perspective
        rewards_p0 = reward_fn(None, None, None, winners, truncated=truncated, gamma=gamma)
        winners_p1 = jnp.where(winners >= 0, 1 - winners, winners)
        rewards_p1 = reward_fn(None, None, None, winners_p1, truncated=truncated, gamma=gamma)

        # Reset obs state for done envs (both players see same dones)
        dones_both = jnp.concatenate([dones, dones])
        osp = reset_done_envs(new_osp, dones_both)

        # Mean owned castles (p0 only, scalar)
        owned_castles_p0 = (obs_p0.cities * obs_p0.owned_cells).sum()

        data = (
            obs_aug,                                                  # (2N, C, H, W)
            masks,                                                    # (2N, H, W, 5)
            temporal,                                                 # (2N, 2, temporal_window)
            actions,                                                  # (2N, 5)
            lps,                                                      # (2N,)
            vals,                                                     # (2N,)
            jnp.concatenate([rewards_p0, rewards_p1]),                # (2N,)
            jnp.concatenate([terminated, terminated]),                # (2N,)
            jnp.concatenate([truncated, truncated]),                  # (2N,)
            jnp.concatenate([winners, winners_p1]),                   # (2N,)
            owned_castles_p0,                                        # scalar
        )

        return (new_states, key, osp, timesteps.last_state, new_osp), data

    (final_states, final_key, final_osp,
     last_pre_reset, last_osp), rollout_data = jax.lax.scan(
        scan_body,
        (states, key, osp_init, states, osp_init),
        None, length=num_steps
    )

    obs, masks, temporal, actions, lps, vals, rews, terminated, truncated, winners, owned_castles = rollout_data

    # Bootstrap values — single 2N batch
    boot_obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(last_pre_reset)
    boot_obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(last_pre_reset)
    boot_obs = cat(boot_obs_p0, boot_obs_p1)
    boot_arr = jax.vmap(obs_to_array)(boot_obs)
    boot_masks = jax.vmap(full_action_mask)(boot_obs)
    boot_aug, boot_osp = jax.vmap(augment_fn)(boot_arr, last_osp)
    boot_aug = boot_aug.astype(jnp.bfloat16)
    boot_temporal = jnp.stack([boot_osp.opponent_army_history, boot_osp.opponent_land_history], axis=1)

    boot_keys = jrandom.split(final_key, 4 * n if symmetry_augmentation else 2 * n)
    if symmetry_augmentation:
        boot_symmetry_codes = jax.vmap(
            lambda k: jrandom.randint(k, (), 0, 8)
        )(boot_keys[:2 * n])
        boot_aug = jax.vmap(transform_augmented_observation)(
            boot_aug, boot_symmetry_codes)
        boot_masks = jax.vmap(transform_action_mask)(
            boot_masks, boot_symmetry_codes)
        boot_keys = boot_keys[2 * n:]
    _, final_val, _, _, _, _ = jax.vmap(network, in_axes=(0, 0, 0, 0, None))(
        boot_aug, boot_masks, boot_temporal, boot_keys, None)

    next_vals = jnp.concatenate([vals[1:], final_val[None]], axis=0)

    rollout_data = (obs, masks, temporal, actions, lps, vals, next_vals, rews, terminated, truncated, winners, owned_castles)
    # Split obs state back for caller
    final_osp0 = jax.tree.map(lambda x: x[:n], final_osp)
    final_osp1 = jax.tree.map(lambda x: x[n:], final_osp)
    return final_states, rollout_data, final_key, final_osp0, final_osp1
