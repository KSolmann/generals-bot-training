"""Play games between two agents."""

from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core.game import get_observation
from networks.castle_mask import full_action_mask

from networks import obs_to_array, reset_done_envs


@partial(
    jax.jit,
    static_argnames=(
        "env", "num_games", "truncation", "greedy_fn_a", "greedy_fn_b",
        "augment_fn_a", "augment_fn_b",
    ),
)
def _play_match_jit(net_a, net_b, env, pool, num_games, truncation, key,
                    obs_state_a, obs_state_b, greedy_fn_a, greedy_fn_b,
                    augment_fn_a, augment_fn_b):
    """Compiled matchup kernel shared by repeated snapshot evaluations."""
    step_fn = (lambda s, a: env.step(s, a, pool)) if pool is not None else env.step

    key, init_key = jrandom.split(key)
    if pool is not None:
        init_idx = jrandom.randint(init_key, (num_games,), 0, pool.armies.shape[0])
        states = jax.tree.map(lambda x: x[init_idx], pool)
    else:
        states = jax.vmap(env.init_state)(jrandom.split(init_key, num_games))

    finished = jnp.zeros(num_games, dtype=jnp.bool_)
    wins_a = jnp.int32(0)
    wins_b = jnp.int32(0)
    draws = jnp.int32(0)

    def scan_body(carry, _):
        states, finished, wins_a, wins_b, draws, obs_state_a, obs_state_b = carry

        obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(states)
        obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(states)

        obs_arr_a = jax.vmap(obs_to_array)(obs_p0)
        masks_a = jax.vmap(full_action_mask)(obs_p0)
        obs_aug_a, obs_state_a = jax.vmap(augment_fn_a)(obs_arr_a, obs_state_a)
        temporal_a = jnp.stack(
            [obs_state_a.opponent_army_history, obs_state_a.opponent_land_history], axis=1)
        action_a = jax.vmap(greedy_fn_a, in_axes=(None, 0, 0, 0))(
            net_a, obs_aug_a, masks_a, temporal_a)

        obs_arr_b = jax.vmap(obs_to_array)(obs_p1)
        masks_b = jax.vmap(full_action_mask)(obs_p1)
        obs_aug_b, obs_state_b = jax.vmap(augment_fn_b)(obs_arr_b, obs_state_b)
        temporal_b = jnp.stack(
            [obs_state_b.opponent_army_history, obs_state_b.opponent_land_history], axis=1)
        action_b = jax.vmap(greedy_fn_b, in_axes=(None, 0, 0, 0))(
            net_b, obs_aug_b, masks_b, temporal_b)

        actions = jnp.stack([action_a, action_b], axis=1)
        timesteps, new_states = jax.vmap(step_fn)(states, actions)

        dones = timesteps.terminated | timesteps.truncated
        new_done = dones & ~finished
        wins_a = wins_a + jnp.sum(new_done & (timesteps.info.winner == 0))
        wins_b = wins_b + jnp.sum(new_done & (timesteps.info.winner == 1))
        draws = draws + jnp.sum(
            new_done & timesteps.truncated & ~timesteps.terminated)
        finished = finished | dones

        obs_state_a = reset_done_envs(obs_state_a, dones)
        obs_state_b = reset_done_envs(obs_state_b, dones)
        return (
            new_states, finished, wins_a, wins_b, draws,
            obs_state_a, obs_state_b,
        ), None

    (_, _, wins_a, wins_b, draws, _, _), _ = jax.lax.scan(
        scan_body,
        (states, finished, wins_a, wins_b, draws, obs_state_a, obs_state_b),
        None,
        length=truncation,
    )
    return wins_a, wins_b, draws


def play_match(agent_a, agent_b, env, pool, num_games, truncation, key):
    """Play num_games between two agents. Returns (wins_a, wins_b, draws) as ints.

    agent_a plays as P0, agent_b plays as P1.
    """
    assert agent_a.pad_to == agent_b.pad_to
    pad_to = agent_a.pad_to

    single_state = agent_a.init_obs_state_fn(pad_to, pad_to)
    batched_state = jax.tree.map(
        lambda x: jnp.repeat(x[None], num_games, axis=0), single_state
    )
    single_state_b = agent_b.init_obs_state_fn(pad_to, pad_to)
    batched_state_b = jax.tree.map(
        lambda x: jnp.repeat(x[None], num_games, axis=0), single_state_b
    )

    w_a, w_b, d = _play_match_jit(
        agent_a.network, agent_b.network, env, pool, num_games, truncation, key,
        batched_state, batched_state_b,
        agent_a.greedy_fn, agent_b.greedy_fn,
        agent_a.augment_fn, agent_b.augment_fn,
    )
    return int(w_a), int(w_b), int(d)


def round_robin(agents, env, pool, num_games, truncation, key):
    """Play all pairs both ways. Returns h2h dict.

    h2h[a][b] = {"wins": int, "losses": int, "draws": int}  (from a's perspective)
    """
    from itertools import combinations

    names = [a.name for a in agents]
    agent_map = {a.name: a for a in agents}
    h2h = {n: {o: {"wins": 0, "losses": 0, "draws": 0} for o in names if o != n} for n in names}

    for a, b in combinations(names, 2):
        for p0, p1 in [(a, b), (b, a)]:
            key, mk = jrandom.split(key)
            w0, w1, d = play_match(agent_map[p0], agent_map[p1], env, pool, num_games, truncation, mk)
            h2h[p0][p1]["wins"] += w0
            h2h[p0][p1]["losses"] += w1
            h2h[p0][p1]["draws"] += d
            h2h[p1][p0]["wins"] += w1
            h2h[p1][p0]["losses"] += w0
            h2h[p1][p0]["draws"] += d

    return h2h


def compute_elo(names, h2h, seed=42, passes=100, k=0.01):
    """Compute ELO from head-to-head dict.

    h2h[a][b] = {"wins": int, "losses": int, "draws": int}
    """
    import random
    from itertools import combinations

    outcomes = []
    for a, b in combinations(names, 2):
        if b not in h2h.get(a, {}):
            continue
        r = h2h[a][b]
        outcomes.extend([(a, b, 1.0)] * r["wins"])
        outcomes.extend([(a, b, 0.0)] * r["losses"])
        outcomes.extend([(a, b, 0.5)] * r["draws"])

    ratings = {n: 1500.0 for n in names}
    rng = random.Random(seed)
    for _ in range(passes):
        rng.shuffle(outcomes)
        for a, b, score in outcomes:
            ea = 1.0 / (1.0 + 10.0 ** ((ratings[b] - ratings[a]) / 400.0))
            ratings[a] += k * (score - ea)
            ratings[b] += k * ((1.0 - score) - (1.0 - ea))
    return ratings


def merge_h2h(base, new):
    """Merge two h2h dicts, summing W/L/D."""
    merged = {}
    all_names = set(base.keys()) | set(new.keys())
    for a in all_names:
        merged[a] = {}
        opponents = set(base.get(a, {}).keys()) | set(new.get(a, {}).keys())
        for b in opponents:
            rb = base.get(a, {}).get(b, {"wins": 0, "losses": 0, "draws": 0})
            rn = new.get(a, {}).get(b, {"wins": 0, "losses": 0, "draws": 0})
            merged[a][b] = {
                "wins": rb["wins"] + rn["wins"],
                "losses": rb["losses"] + rn["losses"],
                "draws": rb["draws"] + rn["draws"],
            }
    return merged
