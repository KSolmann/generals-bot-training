"""Magnet policy: lightweight heuristic action priors for KL anchoring."""

import jax
import jax.numpy as jnp

from generals.modifiers.build_castles import (
    BASE_COST,
    PROXIMITY_DECAY,
    PROXIMITY_PENALTY,
    PROXIMITY_RADIUS,
)

# Augmented obs channel indices
_OWN_ARMY = 1
_ENEMY_ARMY = 2
_SEEN = 4
_CASTLES = 7
_NEUTRAL = 9
_OWNED = 10
_OPPONENT = 11
_TIMESTEP = 14


def _orthogonal_sum(arr):
    """Sum the four non-wrapping orthogonal neighbours of a 2-D array."""
    padded = jnp.pad(arr, 1)
    return (
        padded[:-2, 1:-1] + padded[2:, 1:-1]
        + padded[1:-1, :-2] + padded[1:-1, 2:]
    )


def _destinations(arr):
    """Non-wrapping values at each move destination, shape (4,H,W)."""
    padded = jnp.pad(arr, 1)
    return jnp.stack([
        padded[:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, :-2],
        padded[1:-1, 2:],
    ])


def _move_scores(
    obs,
    score_default=1.0,
    score_neutral=2.0,
    score_enemy=3.0,
    score_castle=5.0,
    score_topk=2.0,
):
    """Return the original four-direction expander logits, shape (4,H,W)."""
    own_army = obs[_OWN_ARMY]
    enemy_army = obs[_ENEMY_ARMY]
    castles = obs[_CASTLES]
    neutral = obs[_NEUTRAL]
    owned = obs[_OWNED]
    opponent = obs[_OPPONENT]

    dest_neutral = _destinations(neutral)
    dest_opponent = _destinations(opponent)
    dest_castles = _destinations(castles)
    dest_enemy_army = _destinations(enemy_army)
    dest_owned = _destinations(owned)
    dest_army = _destinations(obs[0])

    can_capture_enemy = (own_army[None] > dest_enemy_army + 1) & (dest_opponent > 0)
    can_capture_castle = (dest_castles > 0) & (dest_owned == 0) & (own_army[None] > dest_army + 1)

    scores = jnp.full((4, *own_army.shape), score_default)
    scores = jnp.where(dest_neutral > 0, score_neutral, scores)
    scores = jnp.where(can_capture_enemy, score_enemy, scores)
    scores = jnp.where(can_capture_castle, score_castle, scores)

    top5_thresh = jax.lax.sort(own_army.reshape(-1), is_stable=False)[-5]
    top5_mask = (own_army >= top5_thresh) & (own_army > 0)
    return scores + top5_mask[None] * score_topk


def expander_magnet(
    obs, mask,
    score_pass=0.2,
    score_default=1.0,
    score_neutral=2.0,
    score_enemy=3.0,
    score_castle=5.0,
    score_topk=2.0,
):
    """Heuristic distribution favoring expansion and capture.

    Args:
        obs: (C, H, W) augmented observation array
        mask: (H, W, 4) direction validity mask

    Returns:
        (9*H*W,) probability distribution
    """
    H, W = mask.shape[:2]

    scores = _move_scores(obs, score_default, score_neutral, score_enemy, score_castle, score_topk)

    pass_score = jnp.full((1, H, W), score_pass)
    logits = jnp.concatenate([scores, scores, pass_score], axis=0)
    valid_moves = jnp.transpose(mask[..., :4], (2, 0, 1)).astype(jnp.bool_)
    valid_pass = jnp.zeros((1, H, W), dtype=jnp.bool_).at[0, 0, 0].set(True)
    valid = jnp.concatenate([valid_moves, valid_moves, valid_pass], axis=0)
    logits = jnp.where(valid, logits, -1e9)
    return jax.nn.softmax(logits.reshape(-1))


def competition_magnet(
    obs, mask,
    score_pass=-1.0,
    score_default=0.0,
    score_neutral=0.8,
    score_enemy=3.0,
    score_castle=4.5,
    score_topk=0.7,
    score_build=0.8,
    score_vision=0.6,
):
    """Competition-rules prior for expansion, combat, and castle economics.

    Scores are logits: a difference of 1 means about 2.7x the probability per
    legal action, and a difference of 2 means about 7.4x.  The prior therefore
    uses small bonuses for positioning and reserves the large logits for a
    profitable build or an immediate capture.  It is deliberately a soft PPO
    KL prior, not an action override.

    Competition maps contain no neutral castles.  A castle costs at least 35
    armies and produces one army every two turns, giving a best-case payback
    of about 70 turns.  Builds are consequently favoured early/mid-game at
    uncrowded interior sites, but discouraged near the turn-800 deathtouch
    phase, on a threatened tile, or when they consume the player's only large
    stack.
    """
    H, W = mask.shape[:2]
    base_moves = _move_scores(
        obs, score_default, score_neutral, score_enemy, score_castle, score_topk)

    own_army = obs[_OWN_ARMY]
    owned = obs[_OWNED] > 0
    opponent = obs[_OPPONENT] > 0
    structures = ((obs[6] > 0) | (obs[_CASTLES] > 0)) & owned

    # Attack more than the single immediately capturable destination.  Tiles
    # beside the visible enemy are fronts; moving onto or towards those fronts
    # receives a modest bonus while actual captures retain the large bonus in
    # _move_scores.  This is local and fog-safe: it does not invent enemy
    # locations from stale structure memory.
    enemy_neighbours = _orthogonal_sum(opponent.astype(jnp.float32))
    dest_enemy_neighbours = _destinations(enemy_neighbours)
    dest_owned = _destinations(owned)
    outward = ~dest_owned
    pressure_bonus = 0.65 * jnp.clip(dest_enemy_neighbours, 0.0, 2.0) * outward

    # Reward active information gathering in fog-of-war. The persistent seen
    # channel makes this a one-time frontier bonus, so cycling through known
    # territory cannot repeatedly collect it. This is deliberately modest:
    # immediate captures and threatened fronts remain stronger preferences.
    dest_unseen = _destinations(obs[_SEEN] <= 0)
    vision_bonus = score_vision * dest_unseen * outward

    # Full moves are preferred for expansion/captures.  Half moves are useful
    # for feeding a front without emptying its source, but should not duplicate
    # the full-move prior exactly.
    full_scores = base_moves + pressure_bonus + vision_bonus
    half_scores = (
        base_moves - 0.45 + 0.45 * (dest_enemy_neighbours > 0)
        + 0.25 * vision_bonus
    )

    # Exact live price formula from the modifier, reconstructed from augmented
    # observation channels so the magnet remains a pure (obs, mask) function.
    radius = PROXIMITY_RADIUS
    padded = jnp.pad(structures.astype(jnp.float32), radius)
    price = jnp.full((H, W), float(BASE_COST))
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            surcharge = (
                PROXIMITY_PENALTY
                - PROXIMITY_DECAY * (abs(dr) + abs(dc))
            )
            if surcharge > 0:
                price = price + surcharge * padded[
                    radius + dr:radius + dr + H,
                    radius + dc:radius + dc + W,
                ]

    reserve = own_army - price
    # A reserve of 20 is healthy; more than 55 left behind adds no further
    # encouragement.  Leaving fewer than 8 makes the new castle trivial to
    # snipe.  The square-root-like two-part scale avoids overvaluing huge stacks.
    reserve_bonus = (
        0.8 * jnp.clip(reserve / 20.0, 0.0, 1.0)
        + 0.5 * jnp.clip((reserve - 20.0) / 35.0, 0.0, 1.0)
    )

    # Prefer castles with friendly cover. Padding is unowned, so edges do not
    # accidentally receive safety credit through jnp.roll wraparound.
    op = jnp.pad(owned.astype(jnp.float32), 1)
    friendly_neighbors = (
        op[:-2, 1:-1] + op[2:, 1:-1] + op[1:-1, :-2] + op[1:-1, 2:]
    )
    safety_bonus = 0.7 * friendly_neighbors / 4.0

    # Low surcharge is a direct measure of useful spacing from existing
    # production.  At the minimum price this contributes 0.9; it vanishes once
    # nearby structures have added 28 armies to the price.
    spacing_bonus = 0.9 * jnp.clip((63.0 - price) / 28.0, 0.0, 1.0)

    threatened = enemy_neighbours > 0
    threat_penalty = jnp.where(threatened, 2.0, 0.0)
    low_reserve_penalty = jnp.where(reserve < 8.0, 2.5, 0.0)

    # Each castle needs ~70 turns to repay its base cost.  Fade the prior from
    # turn 600 and remove its economic encouragement at deathtouch (turn 800).
    turn = obs[_TIMESTEP, 0, 0]
    time_factor = jnp.clip((800.0 - turn) / 200.0, 0.0, 1.0)
    timing_adjustment = 1.2 * time_factor - 1.2 * (1.0 - time_factor)

    # Diminishing returns prevent the prior from turning every affordable stack
    # into production.  Captured enemy castles count once they are owned.
    castle_count = structures.astype(jnp.float32).sum() - 1.0  # exclude general
    saturation_penalty = 0.35 * jnp.clip(castle_count - 2.0, 0.0, 5.0)

    # Do not liquidate the uniquely strongest army merely because it can pay.
    max_stack = own_army.max()
    sole_big_stack = (own_army >= max_stack) & (max_stack >= 55.0)
    strategic_stack_penalty = jnp.where(sole_big_stack & (reserve < 20.0), 1.2, 0.0)

    build_scores = (
        score_build + reserve_bonus + safety_bonus + spacing_bonus
        + timing_adjustment - threat_penalty - low_reserve_penalty
        - saturation_penalty - strategic_stack_penalty
    )

    pass_score = jnp.full((1, H, W), score_pass)
    logits = jnp.concatenate([full_scores, half_scores, pass_score, build_scores[None]], axis=0)

    # The policy already masks illegal actions. Mask the prior too so its
    # reported distribution is meaningful and shape-compatible with p_dist.
    valid_moves = jnp.transpose(mask[..., :4], (2, 0, 1)).astype(jnp.bool_)
    # Pass has H*W representational aliases but only one semantic meaning.
    # Keeping a single canonical logit prevents board size from multiplying
    # the prior probability of passing.
    valid_pass = jnp.zeros((1, H, W), dtype=jnp.bool_).at[0, 0, 0].set(True)
    valid = jnp.concatenate([
        valid_moves,
        valid_moves,
        valid_pass,
        jnp.transpose(mask[..., 4:5], (2, 0, 1)).astype(jnp.bool_),
    ], axis=0)
    logits = jnp.where(valid, logits, -1e9)
    return jax.nn.softmax(logits.reshape(-1))


def castle_specialist_target(obs, mask, min_margin=0.5):
    """Select a high-confidence, strategically preferred build target.

    The competition magnet supplies the strategic action ranking. The castle
    specialist activates only when its best legal build beats every non-build
    action by ``min_margin`` logits. Castle quantity is deliberately not
    capped: tempo, safety, spacing, timing, and PPO outcomes determine whether
    another castle is worthwhile.
    """
    teacher = competition_magnet(obs, mask)
    height, width = mask.shape[:2]
    cells = height * width
    build_probs = teacher[-cells:]
    nonbuild_probs = teacher[:-cells]
    build_index = jnp.argmax(build_probs)
    target_index = teacher.shape[0] - cells + build_index

    # Softmax probability ratios preserve differences between source logits.
    best_build = build_probs[build_index]
    best_nonbuild = jnp.max(nonbuild_probs)
    clears_margin = best_build >= jnp.exp(min_margin) * best_nonbuild
    has_legal_build = jnp.any(mask[..., 4])
    return target_index, has_legal_build & clears_margin
