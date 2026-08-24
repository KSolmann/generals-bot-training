"""Learner-versus-opponent rollout collection for league training."""

from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core.game import get_observation
from networks import obs_to_array, reset_done_envs
from networks.castle_mask import full_action_mask
from networks.symmetry import (
    inverse_transform_action,
    transform_action_mask,
    transform_augmented_observation,
)


def _select_seat(player0, player1, learner_is_player0):
    """Select matching leaves using a scalar or per-environment seat mask."""
    return jax.tree.map(
        lambda p0, p1: jnp.where(
            learner_is_player0.reshape(
                learner_is_player0.shape
                + (1,) * (p0.ndim - learner_is_player0.ndim)
            ),
            p0,
            p1,
        ),
        player0,
        player1,
    )


def _learner_winners(environment_winners, learner_is_player0):
    """Map engine player IDs to 0=learner, 1=opponent, -1=no winner."""
    return jnp.where(
        environment_winners < 0,
        environment_winners,
        jnp.where(
            learner_is_player0,
            environment_winners,
            1 - environment_winners,
        ),
    )


@partial(
    jax.jit,
    static_argnames=(
        "env",
        "num_steps",
        "reward_fn",
        "learner_augment_fn",
        "opponent_augment_fn",
        "symmetry_augmentation",
    ),
)
def collect_rollout(
    states,
    env,
    learner_network,
    opponent_network,
    key,
    num_steps,
    learner_obs_state,
    opponent_obs_state,
    reward_fn,
    learner_augment_fn,
    opponent_augment_fn,
    gamma,
    learner_seat,
    symmetry_augmentation=False,
    pool=None,
):
    """Collect trajectories from only the learner-controlled seat.

    ``learner_seat`` is a scalar or a stable ``(num_envs,)`` vector of zeros
    and ones. Splitting lanes evenly between seats removes first-player bias
    without swapping identities or corrupting recurrent observation memory.
    The opponent may have a different architecture and its own observation
    adapter; only the shared external action protocol matters.
    """
    num_envs = states.armies.shape[0]
    learner_is_player0 = learner_seat == 0
    step_fn = (
        (lambda state, actions: env.step(state, actions, pool))
        if pool is not None
        else env.step
    )

    def scan_body(carry, _):
        (states, key, learner_memory, opponent_memory,
         _last_pre_reset, _last_learner_memory) = carry

        obs_player0 = jax.vmap(lambda state: get_observation(state, 0))(states)
        obs_player1 = jax.vmap(lambda state: get_observation(state, 1))(states)
        learner_obs = _select_seat(
            obs_player0, obs_player1, learner_is_player0)
        opponent_obs = _select_seat(
            obs_player1, obs_player0, learner_is_player0)

        learner_raw = jax.vmap(obs_to_array)(learner_obs)
        learner_masks = jax.vmap(full_action_mask)(learner_obs)
        learner_aug, new_learner_memory = jax.vmap(learner_augment_fn)(
            learner_raw, learner_memory)
        learner_aug = learner_aug.astype(jnp.bfloat16)
        learner_temporal = jnp.stack(
            [
                new_learner_memory.opponent_army_history,
                new_learner_memory.opponent_land_history,
            ],
            axis=1,
        )

        opponent_raw = jax.vmap(obs_to_array)(opponent_obs)
        opponent_masks = jax.vmap(full_action_mask)(opponent_obs)
        opponent_aug, new_opponent_memory = jax.vmap(opponent_augment_fn)(
            opponent_raw, opponent_memory)
        opponent_aug = opponent_aug.astype(jnp.bfloat16)
        opponent_temporal = jnp.stack(
            [
                new_opponent_memory.opponent_army_history,
                new_opponent_memory.opponent_land_history,
            ],
            axis=1,
        )

        # Keep the two policy calls independent. This supports unlike model
        # sizes and, later, unlike observation stems without padding weights.
        if symmetry_augmentation:
            keys = jrandom.split(key, 3 * num_envs + 1)
            key = keys[0]
            symmetry_codes = jax.vmap(
                lambda k: jrandom.randint(k, (), 0, 8)
            )(keys[1:num_envs + 1])
            learner_aug = jax.vmap(transform_augmented_observation)(
                learner_aug, symmetry_codes)
            learner_masks = jax.vmap(transform_action_mask)(
                learner_masks, symmetry_codes)
            learner_keys = keys[num_envs + 1:2 * num_envs + 1]
            opponent_keys = keys[2 * num_envs + 1:]
        else:
            keys = jrandom.split(key, 2 * num_envs + 1)
            key = keys[0]
            symmetry_codes = jnp.zeros(num_envs, dtype=jnp.int32)
            learner_keys = keys[1:num_envs + 1]
            opponent_keys = keys[num_envs + 1:]
        learner_actions, learner_values, learner_logprobs, _, _, _ = jax.vmap(
            learner_network, in_axes=(0, 0, 0, 0, None)
        )(
            learner_aug,
            learner_masks,
            learner_temporal,
            learner_keys,
            None,
        )
        opponent_actions, _, _, _, _, _ = jax.vmap(
            opponent_network, in_axes=(0, 0, 0, 0, None)
        )(
            opponent_aug,
            opponent_masks,
            opponent_temporal,
            opponent_keys,
            None,
        )

        learner_environment_actions = jax.vmap(
            inverse_transform_action, in_axes=(0, None, 0)
        )(learner_actions, learner_aug.shape[-1], symmetry_codes)

        action_seat_mask = jnp.broadcast_to(
            learner_is_player0, (num_envs,))[:, None]
        actions_player0 = jnp.where(
            action_seat_mask, learner_environment_actions, opponent_actions)
        actions_player1 = jnp.where(
            action_seat_mask, opponent_actions, learner_environment_actions)
        environment_actions = jnp.stack(
            [actions_player0, actions_player1], axis=1)
        timesteps, new_states = jax.vmap(step_fn)(states, environment_actions)

        terminated = timesteps.terminated
        truncated = timesteps.truncated
        dones = terminated | truncated
        environment_winners = timesteps.info.winner
        learner_winners = _learner_winners(
            environment_winners, learner_is_player0)
        rewards = reward_fn(
            None,
            None,
            None,
            learner_winners,
            truncated=truncated,
            gamma=gamma,
        )

        learner_memory = reset_done_envs(new_learner_memory, dones)
        opponent_memory = reset_done_envs(new_opponent_memory, dones)
        owned_castles = (
            learner_obs.castles * learner_obs.owned_cells).sum()

        data = (
            learner_aug,
            learner_masks,
            learner_temporal,
            learner_actions,
            learner_logprobs,
            learner_values,
            rewards,
            terminated,
            truncated,
            learner_winners,
            owned_castles,
        )
        return (
            new_states,
            key,
            learner_memory,
            opponent_memory,
            timesteps.last_state,
            new_learner_memory,
        ), data

    (
        final_states,
        final_key,
        final_learner_memory,
        final_opponent_memory,
        last_pre_reset,
        last_learner_memory,
    ), rollout_data = jax.lax.scan(
        scan_body,
        (
            states,
            key,
            learner_obs_state,
            opponent_obs_state,
            states,
            learner_obs_state,
        ),
        None,
        length=num_steps,
    )

    (
        obs,
        masks,
        temporal,
        actions,
        logprobs,
        values,
        rewards,
        terminated,
        truncated,
        winners,
        owned_castles,
    ) = rollout_data

    # Bootstrap only the learner value function. Opponent values and logprobs
    # are intentionally absent from the PPO buffer.
    boot_player0 = jax.vmap(
        lambda state: get_observation(state, 0))(last_pre_reset)
    boot_player1 = jax.vmap(
        lambda state: get_observation(state, 1))(last_pre_reset)
    boot_obs = _select_seat(
        boot_player0, boot_player1, learner_is_player0)
    boot_raw = jax.vmap(obs_to_array)(boot_obs)
    boot_masks = jax.vmap(full_action_mask)(boot_obs)
    boot_aug, boot_memory = jax.vmap(learner_augment_fn)(
        boot_raw, last_learner_memory)
    boot_aug = boot_aug.astype(jnp.bfloat16)
    boot_temporal = jnp.stack(
        [
            boot_memory.opponent_army_history,
            boot_memory.opponent_land_history,
        ],
        axis=1,
    )
    boot_keys = jrandom.split(
        final_key, 2 * num_envs if symmetry_augmentation else num_envs)
    if symmetry_augmentation:
        boot_symmetry_codes = jax.vmap(
            lambda k: jrandom.randint(k, (), 0, 8)
        )(boot_keys[:num_envs])
        boot_aug = jax.vmap(transform_augmented_observation)(
            boot_aug, boot_symmetry_codes)
        boot_masks = jax.vmap(transform_action_mask)(
            boot_masks, boot_symmetry_codes)
        boot_keys = boot_keys[num_envs:]
    _, final_values, _, _, _, _ = jax.vmap(
        learner_network, in_axes=(0, 0, 0, 0, None)
    )(boot_aug, boot_masks, boot_temporal, boot_keys, None)
    next_values = jnp.concatenate([values[1:], final_values[None]], axis=0)

    return (
        final_states,
        (
            obs,
            masks,
            temporal,
            actions,
            logprobs,
            values,
            next_values,
            rewards,
            terminated,
            truncated,
            winners,
            owned_castles,
        ),
        final_key,
        final_learner_memory,
        final_opponent_memory,
    )
