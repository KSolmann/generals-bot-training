"""Evaluation functions: play network vs random or vs opponent."""

import jax
import jax.numpy as jnp
import jax.random as jrandom
import equinox as eqx
from typing import NamedTuple

from generals.core.game import get_observation
from networks.castle_mask import full_action_mask

from networks import (
    obs_to_array,
    random_action,
    reset_done_envs,
)
from evals.agent import Agent
from evals.ref_eval import ref_eval


def competition_expander_action(key, obs):
    """Exact JAX port of competition/agents/expander_python/agent.py.

    ``key`` is accepted for the common ``(key, observation)`` opponent
    interface but intentionally
    unused: the Python agent is deterministic, including first-in-scan-order
    tie breaking and fallback selection.
    """
    del key
    h, w = obs.armies.shape
    rows = jnp.arange(h)[:, None, None]
    cols = jnp.arange(w)[None, :, None]
    directions = jnp.asarray([[-1, 0], [1, 0], [0, -1], [0, 1]], jnp.int32)
    dest_rows = rows + directions[None, None, :, 0]
    dest_cols = cols + directions[None, None, :, 1]
    in_bounds = (
        (dest_rows >= 0) & (dest_rows < h)
        & (dest_cols >= 0) & (dest_cols < w)
    )
    safe_rows = jnp.clip(dest_rows, 0, h - 1)
    safe_cols = jnp.clip(dest_cols, 0, w - 1)

    # The stdio agent treats both mountains and a structure hidden in fog as
    # impassable. Ordinary fog remains passable.
    passable = ~obs.mountains[safe_rows, safe_cols] & ~obs.structures_in_fog[safe_rows, safe_cols]
    valid = (
        obs.owned_cells[:, :, None] & (obs.armies[:, :, None] > 1)
        & in_bounds & passable
    )

    src_army = jnp.broadcast_to(obs.armies[:, :, None], (h, w, 4))
    dest_army = obs.armies[safe_rows, safe_cols]
    dest_opponent = obs.opponent_cells[safe_rows, safe_cols]
    dest_owned = obs.owned_cells[safe_rows, safe_cols]
    dest_visible_neutral = (
        ~dest_owned & ~dest_opponent
        & ~obs.fog_cells[safe_rows, safe_cols]
        & ~obs.structures_in_fog[safe_rows, safe_cols]
    )
    can_capture = src_army > dest_army + 1
    expansion = dest_opponent | dest_visible_neutral
    scores = src_army.astype(jnp.float32)
    scores = scores * jnp.where(expansion, 10.0, 1.0)
    scores = scores * jnp.where(dest_opponent, 2.0, 1.0)
    scores = jnp.where(valid & can_capture, scores, -jnp.inf)

    flat_scores = scores.reshape(-1)
    flat_valid = valid.reshape(-1)
    has_capture = jnp.any(jnp.isfinite(flat_scores))
    has_valid = jnp.any(flat_valid)
    capture_idx = jnp.argmax(flat_scores)
    fallback_idx = jnp.argmax(flat_valid)
    selected = jnp.where(has_capture, capture_idx, fallback_idx)
    row, rem = divmod(selected, w * 4)
    col, direction = divmod(rem, 4)
    move = jnp.asarray([0, row, col, direction, 0], jnp.int32)
    return jnp.where(has_valid, move, jnp.asarray([1, 0, 0, 0, 0], jnp.int32))


@jax.jit(static_argnames=[
    "env", "truncation", "n_maps", "grid_size", "augment_fn", "reset_fn",
    "greedy_fn", "opponent_fn",
])
def evaluate_vs_policy(env, network, key, truncation, n_maps, grid_size,
                       obs_state, augment_fn, reset_fn, greedy_fn,
                       opponent_fn, pool=None):
    """Play n_maps maps as both player positions against ``opponent_fn``.

    Each map is played twice: once with network as p0, once as p1.
    Returns (wins, losses, draws, finished, won_both, lost_both, split,
    mean_end_turn, mean_win_turn, key).
    """
    step_fn = (lambda s, a: env.step(s, a, pool)) if pool is not None else env.step
    key, key_fwd, key_rev, init_key = jrandom.split(key, 4)

    # env.init_state() always creates max_size x max_size. Sampling from the
    # generated pool preserves the competition's full rectangular 18-21 map
    # distribution. Reuse the exact same maps for the reversed-seat games.
    if pool is not None:
        init_idx = jrandom.randint(init_key, (n_maps,), 0, pool.armies.shape[0])
        initial_states = jax.tree.map(lambda x: x[init_idx], pool)
    else:
        init_keys = jrandom.split(init_key, n_maps)
        initial_states = jax.vmap(env.init_state)(init_keys)

    # ---- Forward: network=p0, random=p1 ----
    states_fwd = initial_states

    def scan_fwd(carry, turn):
        states, rng, finished, net_won, net_lost, drew, end_turns, win_turns, obs_st = carry
        obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(states)
        obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(states)

        obs_arr = jax.vmap(obs_to_array)(obs_p0)
        masks = jax.vmap(full_action_mask)(obs_p0)
        obs_aug, obs_st = jax.vmap(augment_fn)(obs_arr, obs_st)
        temporal = jnp.stack([obs_st.opponent_army_history, obs_st.opponent_land_history], axis=1)
        a0 = jax.vmap(greedy_fn, in_axes=(None, 0, 0, 0))(network, obs_aug, masks, temporal)

        rng, *ks = jrandom.split(rng, n_maps + 1)
        a1 = jax.vmap(opponent_fn)(jnp.stack(ks), obs_p1)

        actions = jnp.stack([a0, a1], axis=1)
        timesteps, new_states = jax.vmap(step_fn)(states, actions)

        dones = timesteps.terminated | timesteps.truncated
        new_done = dones & ~finished
        net_won = net_won | (new_done & (timesteps.info.winner == 0))
        net_lost = net_lost | (new_done & (timesteps.info.winner == 1))
        drew = drew | (new_done & timesteps.truncated & ~timesteps.terminated)
        end_turns = end_turns + jnp.sum(new_done * turn)
        win_turns = win_turns + jnp.sum(
            new_done * (timesteps.info.winner == 0) * turn)
        finished = finished | dones
        obs_st = reset_done_envs(obs_st, dones)

        return (
            new_states, rng, finished, net_won, net_lost, drew,
            end_turns, win_turns, obs_st,
        ), None

    z = jnp.zeros(n_maps, jnp.bool_)
    (_, _, fwd_fin, fwd_won, fwd_lost, fwd_drew,
     fwd_end_turns, fwd_win_turns, _), _ = jax.lax.scan(
        scan_fwd,
        (states_fwd, key_fwd, z, z, z, z, jnp.int32(0), jnp.int32(0), obs_state),
        jnp.arange(1, truncation + 1, dtype=jnp.int32))

    # ---- Reverse: random=p0, network=p1 ----
    states_rev = initial_states

    def scan_rev(carry, turn):
        states, rng, finished, net_won, net_lost, drew, end_turns, win_turns, obs_st = carry
        obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(states)
        obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(states)

        obs_arr = jax.vmap(obs_to_array)(obs_p1)
        masks = jax.vmap(full_action_mask)(obs_p1)
        obs_aug, obs_st = jax.vmap(augment_fn)(obs_arr, obs_st)
        temporal = jnp.stack([obs_st.opponent_army_history, obs_st.opponent_land_history], axis=1)
        a1 = jax.vmap(greedy_fn, in_axes=(None, 0, 0, 0))(network, obs_aug, masks, temporal)

        rng, *ks = jrandom.split(rng, n_maps + 1)
        a0 = jax.vmap(opponent_fn)(jnp.stack(ks), obs_p0)

        actions = jnp.stack([a0, a1], axis=1)
        timesteps, new_states = jax.vmap(step_fn)(states, actions)

        dones = timesteps.terminated | timesteps.truncated
        new_done = dones & ~finished
        net_won = net_won | (new_done & (timesteps.info.winner == 1))
        net_lost = net_lost | (new_done & (timesteps.info.winner == 0))
        drew = drew | (new_done & timesteps.truncated & ~timesteps.terminated)
        end_turns = end_turns + jnp.sum(new_done * turn)
        win_turns = win_turns + jnp.sum(
            new_done * (timesteps.info.winner == 1) * turn)
        finished = finished | dones
        obs_st = reset_done_envs(obs_st, dones)

        return (
            new_states, rng, finished, net_won, net_lost, drew,
            end_turns, win_turns, obs_st,
        ), None

    z = jnp.zeros(n_maps, jnp.bool_)
    (_, _, rev_fin, rev_won, rev_lost, rev_drew,
     rev_end_turns, rev_win_turns, _), _ = jax.lax.scan(
        scan_rev,
        (states_rev, key_rev, z, z, z, z, jnp.int32(0), jnp.int32(0), obs_state),
        jnp.arange(1, truncation + 1, dtype=jnp.int32))

    # ---- Aggregate ----
    total_wins = jnp.sum(fwd_won) + jnp.sum(rev_won)
    total_losses = jnp.sum(fwd_lost) + jnp.sum(rev_lost)
    total_draws = jnp.sum(fwd_drew) + jnp.sum(rev_drew)
    total_finished = jnp.sum(fwd_fin) + jnp.sum(rev_fin)

    # Paired map stats (maps where both games had decisive outcomes)
    both_decisive = (fwd_won | fwd_lost) & (rev_won | rev_lost)
    won_both = jnp.sum(both_decisive & fwd_won & rev_won)
    lost_both = jnp.sum(both_decisive & fwd_lost & rev_lost)
    split = jnp.sum(both_decisive & ((fwd_won & rev_lost) | (fwd_lost & rev_won)))
    mean_end_turn = (fwd_end_turns + rev_end_turns) / jnp.maximum(total_finished, 1)
    mean_win_turn = (fwd_win_turns + rev_win_turns) / jnp.maximum(total_wins, 1)

    return (total_wins, total_losses, total_draws, total_finished,
            won_both, lost_both, split, mean_end_turn, mean_win_turn, key)


def evaluate(env, network, key, truncation, n_maps, grid_size,
             obs_state, augment_fn, reset_fn, greedy_fn, pool=None):
    """Play paired maps against the random baseline."""
    return evaluate_vs_policy(
        env, network, key, truncation, n_maps, grid_size, obs_state,
        augment_fn, reset_fn, greedy_fn, random_action, pool=pool,
    )


class EvalCtx(NamedTuple):
    """Loop-invariant context for periodic_eval (network plumbing + reference setup)."""
    bundle: dict
    single_state: object
    augment_fn: object
    reset_fn: object
    greedy_fn: object
    ref_agents: object
    ref_h2h: object
    ref_eval_env: object
    ref_eval_pool: object
    snapshot_agents: object
    previous_snapshot_agents: object
    snapshot_eval_env: object
    snapshot_eval_pool: object


def periodic_eval(it, cfg, eval_freq, network, ema_params, static,
                  eval_env, eval_pool, ev, logger, key, last_eval_wr):
    """Eval vs random (+ reference ELO) on eval iters; logs results.

    Returns (eval_ran, last_eval_wr, key). last_eval_wr updates only when the
    vs-random eval runs (it drives curriculum advancement).
    """
    eval_ran = False
    eval_network = eqx.combine(ema_params, static) if cfg.eval_ema_only else network
    # eval_freq=0 is useful for rollout-only smoke tests and explicitly means
    # disabled. Avoid both the iteration-zero evaluation and modulo-by-zero.
    if eval_freq > 0 and (it == 0 or (it + 1) % eval_freq == 0):
        key, eval_key = jrandom.split(key)
        n_maps = max(cfg.eval_games // 2, 1)
        eval_obs_state = jax.tree.map(
            lambda x: jnp.tile(x, (n_maps, *([1] * x.ndim))), ev.single_state)
        ew, el, ed, edone, wb, lb, sp, mean_end_turn, mean_win_turn, _ = evaluate(
            eval_env, eval_network, eval_key, cfg.truncation, n_maps, cfg.pad_to,
            eval_obs_state, ev.augment_fn, ev.reset_fn, ev.greedy_fn, pool=eval_pool)
        ew, el, ed, edone = int(ew), int(el), int(ed), int(edone)
        wb, lb, sp = int(wb), int(lb), int(sp)
        mean_end_turn, mean_win_turn = float(mean_end_turn), float(mean_win_turn)
        last_eval_wr = ew / max(edone, 1)
        eval_ran = True
        print(f"  EVAL: {ew}W/{el}L/{ed}D ({last_eval_wr * 100:.0f}%) greedy vs random | Maps({n_maps}): {wb}WB/{lb}LB/{sp}S")
        logger.log_eval(it, ew, el, ed, edone)
        logger.log(it, {
            "eval/won_both": wb / max(n_maps, 1),
            "eval/lost_both": lb / max(n_maps, 1),
            "eval/split": sp / max(n_maps, 1),
            "eval/mean_end_turn": mean_end_turn,
            "eval/mean_win_turn": mean_win_turn,
        })

    if cfg.expander_eval_every > 0 and (
        it == 0 or (it + 1) % cfg.expander_eval_every == 0
    ):
        # Fixed diagnostic maps make changes across iterations interpretable.
        # The curriculum-gating evaluation above intentionally uses fresh maps.
        expander_key = jrandom.fold_in(
            jrandom.PRNGKey(cfg.benchmark_seed), jnp.uint32(1))
        n_maps = max(cfg.expander_eval_games // 2, 1)
        expander_obs_state = jax.tree.map(
            lambda x: jnp.tile(x, (n_maps, *([1] * x.ndim))), ev.single_state)
        diagnostic_env = ev.snapshot_eval_env or eval_env
        diagnostic_pool = ev.snapshot_eval_pool if ev.snapshot_eval_pool is not None else eval_pool
        xw, xl, xd, xdone, xwb, xlb, xsp, x_end_turn, x_win_turn, _ = evaluate_vs_policy(
            diagnostic_env, eval_network, expander_key, diagnostic_env.truncation,
            n_maps, cfg.pad_to,
            expander_obs_state, ev.augment_fn, ev.reset_fn, ev.greedy_fn,
            competition_expander_action, pool=diagnostic_pool,
        )
        xw, xl, xd, xdone = int(xw), int(xl), int(xd), int(xdone)
        xwb, xlb, xsp = int(xwb), int(xlb), int(xsp)
        x_end_turn, x_win_turn = float(x_end_turn), float(x_win_turn)
        xwr = xw / max(xdone, 1)
        print(
            f"  EXPANDER_EVAL: {xw}W/{xl}L/{xd}D ({xwr * 100:.0f}%) "
            f"greedy vs competition expander | Maps({n_maps}): "
            f"{xwb}WB/{xlb}LB/{xsp}S | mean win turn {x_win_turn:.0f}"
        )
        logger.log(it, {
            "expander_eval/wins": xw,
            "expander_eval/losses": xl,
            "expander_eval/draws": xd,
            "expander_eval/finished": xdone,
            "expander_eval/win_rate": xwr,
            "expander_eval/draw_rate": xd / max(xdone, 1),
            "expander_eval/won_both": xwb / max(n_maps, 1),
            "expander_eval/lost_both": xlb / max(n_maps, 1),
            "expander_eval/split": xsp / max(n_maps, 1),
            "expander_eval/mean_end_turn": x_end_turn,
            "expander_eval/mean_win_turn": x_win_turn,
        }, event="expander_evaluation", force_json=True)

    if ev.ref_agents and (it == 0 or (it + 1) % cfg.ref_eval_every == 0):
        ema_network = eqx.combine(ema_params, static)
        ema_agent = Agent(ema_network, cfg, ev.bundle, name="_ema")
        if cfg.eval_ema_only:
            candidates = [ema_agent]
        else:
            candidates = [Agent(network, cfg, ev.bundle, name="_current"), ema_agent]
        key, ref_key = jrandom.split(key)
        ratings, full_h2h = ref_eval(
            candidates=candidates,
            ref_agents=ev.ref_agents, ref_h2h=ev.ref_h2h,
            env=ev.ref_eval_env, pool=ev.ref_eval_pool,
            num_games=cfg.ref_eval_games,
            truncation=ev.ref_eval_env.truncation,
            key=ref_key,
        )
        ref_names = [a.name for a in ev.ref_agents]
        max_ref_elo = max(ratings[n] for n in ref_names)
        if cfg.eval_ema_only:
            print(f"  REF_EVAL ELO (iter {it+1}): ema={ratings['_ema']:.0f}")
        else:
            print(f"  REF_EVAL ELO (iter {it+1}): current={ratings['_current']:.0f} ema={ratings['_ema']:.0f}")
        ref_metrics = {
            "ref_elo/ema": ratings["_ema"],
            "ref_elo/ema_vs_max": ratings["_ema"] - max_ref_elo,
        }
        if not cfg.eval_ema_only:
            ref_metrics["ref_elo/current"] = ratings["_current"]
            ref_metrics["ref_elo/current_vs_max"] = ratings["_current"] - max_ref_elo
        for rn in ref_names:
            for cand_tag in [c.name for c in candidates]:
                r = full_h2h.get(cand_tag, {}).get(rn, {})
                w, l, d = r.get("wins", 0), r.get("losses", 0), r.get("draws", 0)
                tot = w + l + d
                wr = w / tot if tot > 0 else 0.0
                tag = "current" if cand_tag == "_current" else "ema"
                ref_metrics[f"ref_wr/{tag}_vs_{rn}"] = wr
        logger.log(it, ref_metrics)

    if cfg.snapshot_eval_every > 0 and (
        ev.snapshot_agents or cfg.snapshot_eval_include_previous
        or cfg.snapshot_eval_self_history_every > 0
    ) and (
        it == 0 or it % cfg.snapshot_eval_every == 0
    ):
        ema_network = eqx.combine(ema_params, static)
        if cfg.snapshot_eval_both:
            candidates = [
                Agent(network, cfg, ev.bundle, name="_snapshot_candidate_current"),
                Agent(ema_network, cfg, ev.bundle, name="_snapshot_candidate_ema"),
            ]
            previous_network = ema_network
        elif cfg.snapshot_eval_use_ema:
            candidates = [Agent(
                ema_network, cfg, ev.bundle,
                name="_snapshot_candidate_ema")]
            previous_network = ema_network
        else:
            candidates = [Agent(
                network, cfg, ev.bundle,
                name="_snapshot_candidate_current")]
            previous_network = network
        opponents = list(ev.snapshot_agents) + list(ev.previous_snapshot_agents)
        snapshot_metrics = {}
        if opponents:
            snapshot_key = jrandom.fold_in(
                jrandom.PRNGKey(cfg.benchmark_seed), jnp.uint32(2))
            _, snapshot_h2h = ref_eval(
                candidates=candidates, ref_agents=opponents, ref_h2h={},
                env=ev.snapshot_eval_env, pool=ev.snapshot_eval_pool,
                num_games=cfg.snapshot_eval_games,
                truncation=ev.snapshot_eval_env.truncation,
                key=snapshot_key,
            )
            for candidate in candidates:
                candidate_tag = (
                    "current" if candidate.name.endswith("current") else "ema")
                for opponent in opponents:
                    result = snapshot_h2h.get(
                        candidate.name, {}).get(opponent.name, {})
                    wins = result.get("wins", 0)
                    losses = result.get("losses", 0)
                    draws = result.get("draws", 0)
                    total = wins + losses + draws
                    decisive = wins + losses
                    tag = "".join(
                        c if c.isalnum() else "_" for c in opponent.name
                    ).strip("_")
                    prefix = f"snapshot_eval/{tag}"
                    if len(candidates) > 1:
                        prefix = f"snapshot_eval/{candidate_tag}_vs_{tag}"
                    snapshot_metrics.update({
                        f"{prefix}/wins": wins,
                        f"{prefix}/losses": losses,
                        f"{prefix}/draws": draws,
                        f"{prefix}/score": (
                            wins + 0.5 * draws) / max(total, 1),
                        f"{prefix}/decisive_win_rate": (
                            wins / max(decisive, 1)),
                    })
            logger.log(
                it, snapshot_metrics, event="snapshot_evaluation", force_json=True)

        completed = cfg.iteration_offset + it
        capture_self_history = (
            cfg.snapshot_eval_self_history_every > 0
            and (
                completed == 0
                or completed % cfg.snapshot_eval_self_history_every == 0
            )
        )
        if capture_self_history:
            # Arrays are immutable and EMA parameters are rebound on every
            # update, so each Agent remains a stable historical policy.
            ev.previous_snapshot_agents.append(Agent(
                previous_network, cfg, ev.bundle,
                name=f"self_run_ema_{completed}"))
            max_history = cfg.snapshot_eval_self_history_size
            if len(ev.previous_snapshot_agents) > max_history:
                del ev.previous_snapshot_agents[:-max_history]
        elif cfg.snapshot_eval_include_previous:
            # JAX arrays are immutable and ema_params is rebound on update, so
            # this remains a stable one-benchmark-interval-old policy.
            ev.previous_snapshot_agents[:] = [Agent(
                previous_network, cfg, ev.bundle,
                name="previous_run_snapshot")]

    return eval_ran, last_eval_wr, key
