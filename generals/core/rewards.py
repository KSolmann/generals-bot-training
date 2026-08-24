import jax
import jax.numpy as jnp

from generals.core.observation import Observation


def compute_num_castles_owned(observation: Observation) -> jnp.ndarray:
    """Count number of castles owned by the agent."""
    owned_castles_mask = observation.castles & observation.owned_cells
    num_castles_owned = jnp.sum(owned_castles_mask)
    return num_castles_owned.astype(jnp.float32)


def compute_num_generals_owned(observation: Observation) -> jnp.ndarray:
    """Count number of generals owned by the agent."""
    owned_generals_mask = observation.generals & observation.owned_cells
    num_generals_owned = jnp.sum(owned_generals_mask)
    return num_generals_owned.astype(jnp.float32)


@jax.jit
def calculate_army_size(castles: jnp.ndarray, ownership: jnp.ndarray) -> jnp.ndarray:
    """Calculate total army size in castles (castles/generals) owned by the player."""
    return jnp.sum(castles * ownership).astype(jnp.float32)


@jax.jit
def castle_reward_fn(
    prior_obs: Observation,
    prior_action: jnp.ndarray,
    obs: Observation,
    shaping_weight: float = 0.3
) -> jnp.ndarray:
    """
    Reward function that shapes the reward based on the number of castles owned.

    Args:
        shaping_weight: Weight for castle change shaping term
    """
    original_reward = (
        compute_num_generals_owned(obs) - compute_num_generals_owned(prior_obs)
    )

    # If game is done, don't shape the reward
    game_done = (obs.owned_army_count == 0) | (obs.opponent_army_count == 0)

    castle_now = calculate_army_size(obs.castles, obs.owned_cells)
    castle_prev = calculate_army_size(prior_obs.castles, prior_obs.owned_cells)
    castle_change = castle_now - castle_prev

    shaped_reward = original_reward + shaping_weight * castle_change

    return jnp.where(game_done, original_reward, shaped_reward)


@jax.jit
def ratio_reward_fn(
    prior_obs: Observation,
    prior_action: jnp.ndarray,
    obs: Observation,
    clip_value: float = 1.5,
    shaping_weight: float = 0.5
) -> jnp.ndarray:
    """
    Reward function that shapes based on army ratio between player and opponent.

    Args:
        clip_value: Maximum ratio for clipping
        shaping_weight: Weight for ratio shaping term
    """
    original_reward = (
        compute_num_generals_owned(obs) - compute_num_generals_owned(prior_obs)
    )

    # If game is done, don't shape the reward
    game_done = (obs.owned_army_count == 0) | (obs.opponent_army_count == 0)

    def calculate_ratio_reward(my_army: jnp.ndarray, opponent_army: jnp.ndarray) -> jnp.ndarray:
        ratio = my_army / jnp.maximum(opponent_army, 1.0)  # Avoid division by zero
        ratio = jnp.log(ratio) / jnp.log(clip_value)
        return jnp.clip(ratio, -1.0, 1.0)

    prev_ratio_reward = calculate_ratio_reward(
        prior_obs.owned_army_count.astype(jnp.float32),
        prior_obs.opponent_army_count.astype(jnp.float32)
    )
    current_ratio_reward = calculate_ratio_reward(
        obs.owned_army_count.astype(jnp.float32),
        obs.opponent_army_count.astype(jnp.float32)
    )
    ratio_reward = current_ratio_reward - prev_ratio_reward

    shaped_reward = original_reward + shaping_weight * ratio_reward

    return jnp.where(game_done, original_reward, shaped_reward)


@jax.jit
def win_lose_reward_fn(
    prior_obs: Observation,
    prior_action: jnp.ndarray,
    obs: Observation
) -> jnp.ndarray:
    """
    Simple reward function based on generals owned with small bonus for splitting.
    """
    original_reward = (
        compute_num_generals_owned(obs) - compute_num_generals_owned(prior_obs)
    )

    # Encourage splitting a bit
    split_bonus = jnp.where(prior_action[4] == 1, 0.0015, 0.0)

    return original_reward + split_bonus


@jax.jit
def composite_reward_fn(
    prior_obs: Observation,
    prior_action: jnp.ndarray,
    obs: Observation,
    done: jnp.ndarray,
    castle_weight: float = 0.4,
    ratio_weight: float = 0.3,
    maximum_army_ratio: float = 1.6,
    maximum_land_ratio: float = 1.3
) -> jnp.ndarray:
    """
    Composite reward function combining multiple reward signals.

    `done` must be the environment's real terminated|truncated flag --
    NOT re-derived from army counts (owned_army_count==0 is not a
    reliable done signal; it can be near-zero mid-game). Shaping terms
    are suppressed once done is True, so a loss or a truncation-draw
    can no longer accumulate positive shaped reward on its final step.
    """
    original_reward = (
        compute_num_generals_owned(obs) - compute_num_generals_owned(prior_obs)
    )

    def calculate_ratio_reward(mine, opponents, max_ratio):
        ratio = mine / jnp.maximum(opponents, 1.0)
        ratio = jnp.log(ratio) / jnp.log(max_ratio)
        return jnp.clip(ratio, -1.0, 1.0)

    previous_army_ratio = calculate_ratio_reward(
        prior_obs.owned_army_count.astype(jnp.float32),
        prior_obs.opponent_army_count.astype(jnp.float32),
        maximum_army_ratio
    )
    current_army_ratio = calculate_ratio_reward(
        obs.owned_army_count.astype(jnp.float32),
        obs.opponent_army_count.astype(jnp.float32),
        maximum_army_ratio
    )
    army_reward = current_army_ratio - previous_army_ratio

    previous_land_ratio = calculate_ratio_reward(
        prior_obs.owned_land_count.astype(jnp.float32),
        prior_obs.opponent_land_count.astype(jnp.float32),
        maximum_land_ratio
    )
    current_land_ratio = calculate_ratio_reward(
        obs.owned_land_count.astype(jnp.float32),
        obs.opponent_land_count.astype(jnp.float32),
        maximum_land_ratio
    )
    land_reward = current_land_ratio - previous_land_ratio

    castle_reward = compute_num_castles_owned(obs) - compute_num_castles_owned(prior_obs)

    shaped_reward = (
        original_reward
        + ratio_weight * army_reward
        + castle_weight * castle_reward
        + ratio_weight * land_reward
    )

    return jnp.where(done, original_reward, shaped_reward)


@jax.jit
def sparse_win_loss_reward_fn(
    prior_obs: Observation,
    prior_action: jnp.ndarray,
    obs: Observation,
    done: jnp.ndarray,
) -> jnp.ndarray:
    """Pure sparse win/loss signal -- 0 on every non-terminal step, the
    raw generals-owned delta (+1 win / -1 loss / 0 draw) on terminal
    steps only. No shaping. Per the reward-shaping ablation in the
    zero-v3-successor paper: at high rollout throughput (games actually
    finishing in volume), shaped reward biases toward material-rich
    non-winning states and destabilizes late training; sparse reward
    converges cleanly once enough episodes complete per iteration to
    make the signal non-trivial."""
    outcome = compute_num_generals_owned(obs) - compute_num_generals_owned(prior_obs)
    return jnp.where(done, outcome, jnp.zeros_like(outcome))


@jax.jit
def practical_reward_fn(
    prior_obs: Observation,
    prior_action: jnp.ndarray,
    obs: Observation,
    done: jnp.ndarray,
) -> jnp.ndarray:

    # ------------------------------------------------------------
    # Terminal objective
    # ------------------------------------------------------------

    prev_general = compute_num_generals_owned(prior_obs)
    curr_general = compute_num_generals_owned(obs)

    terminal = curr_general - prev_general

    # ------------------------------------------------------------
    # Army advantage
    #
    # tanh keeps this bounded and makes the reward symmetric.
    # ------------------------------------------------------------

    prev_my_army = prior_obs.owned_army_count.astype(jnp.float32)
    prev_enemy_army = prior_obs.opponent_army_count.astype(jnp.float32)

    curr_my_army = obs.owned_army_count.astype(jnp.float32)
    curr_enemy_army = obs.opponent_army_count.astype(jnp.float32)

    prev_army_adv = jnp.tanh(
        (prev_my_army - prev_enemy_army) /
        jnp.maximum(prev_my_army + prev_enemy_army, 1.0)
    )

    curr_army_adv = jnp.tanh(
        (curr_my_army - curr_enemy_army) /
        jnp.maximum(curr_my_army + curr_enemy_army, 1.0)
    )

    army_progress = curr_army_adv - prev_army_adv

    # ------------------------------------------------------------
    # Land advantage
    # ------------------------------------------------------------

    prev_my_land = prior_obs.owned_land_count.astype(jnp.float32)
    prev_enemy_land = prior_obs.opponent_land_count.astype(jnp.float32)

    curr_my_land = obs.owned_land_count.astype(jnp.float32)
    curr_enemy_land = obs.opponent_land_count.astype(jnp.float32)

    prev_land_adv = (
        prev_my_land - prev_enemy_land
    ) / jnp.maximum(prev_my_land + prev_enemy_land, 1.0)

    curr_land_adv = (
        curr_my_land - curr_enemy_land
    ) / jnp.maximum(curr_my_land + curr_enemy_land, 1.0)

    land_progress = curr_land_adv - prev_land_adv

    # ------------------------------------------------------------
    # Castle progress
    # ------------------------------------------------------------

    prev_castle_army = calculate_army_size(
        prior_obs.castles,
        prior_obs.owned_cells,
    )

    curr_castle_army = calculate_army_size(
        obs.castles,
        obs.owned_cells,
    )

    castle_progress = (
        curr_castle_army - prev_castle_army
    ) / 100.0

    # ------------------------------------------------------------
    # Dense shaping
    # ------------------------------------------------------------

    shaping = (
        0.05 * army_progress
        + 0.02 * land_progress
        + 0.01 * castle_progress
    )

    # Never let shaping replace the terminal objective.
    return jnp.where(
        done,
        terminal,
        shaping,
    )